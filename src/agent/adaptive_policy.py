"""Online Test-Time Safe Policy Adaptation (Primal-Dual Mirror Descent) for PSR-Agent.

Implements the label-free online learning loop:
    State s_t -> Policy pi_{theta_t, lambda_t}(a | R, s_t) -> Safe Update -> Feedback

- Anchors to Engine D (physics) or Engine E (cached LLM) prior pi_0.
- Updates 7-D evidence-feature trust weights theta_t in Theta via Projected Online
  Mirror Descent (Exponentiated Gradient + exact generalized-KL bisection).
- Updates Primal-Dual safety multiplier lambda_t >= 0 via projected dual ascent on
  realized whitened covariance drift delta_A^(k) - delta_target, adaptively tightening
  both action risk penalties and step damping gamma_k(lambda_k).
- Supports short horizons (T_max = 3) via two feedback updates per round:
  within-round counterfactual probe adaptation + across-round paired shadow adaptation.
- Enforces Theorem 1 Part (iii) exact monotone progress via a frozen baseline review
  partition P_* while allowing candidate proposals R_t to evolve dynamically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.agent.backends import Action, DecisionBackend, RegionDecision
from src.datasets.loader import SceneData
from src.detectors.grx import (
    GRXState,
    compute_kish_neff,
    fit_weighted_grx,
    proposition2_whitened_drift_certificate,
)
from src.physics.descriptors import (
    build_scene_evidence_context,
    extract_region_descriptors,
)
from src.physics.proposal import (
    CandidateRegion,
    compute_tail_probability,
    propose_regions,
)
from src.purification.psr_loop import (
    PSRConfig,
    PSRRunResult,
    _global_evidence_utility,
    _region_utility,
    apply_damped_budgeted_update,
    build_target_weights,
)
from src.purification.rank_projection import certified_rank_projection, compute_rank_drop

# 3-action space: index 0 = a_- (downweight / TARGET), 1 = a_0 (neutral / ABSTAIN), 2 = a_+ (upweight / BG)
ACTION_ORDER = ("a_minus", "a_zero", "a_plus")

# Fixed 3 x 7 feature-to-action compatibility matrix V:
# Features: [E_mat, eta, crd_support, edge_explain, repeat_score, is_impulse, is_stripe]
COMPAT_V = np.array(
    [
        [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],   # a_- (TARGET downweight)
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],        # a_0 (ABSTAIN / ARTIFACT neutral)
        [-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],   # a_+ (BACKGROUND upweight)
    ],
    dtype=np.float64,
)


@dataclass
class AdaptivePolicyConfig:
    eps_prior: float = 0.05
    kappa: float = 0.50
    eta_theta: float = 0.50
    zeta_kl: float = 0.02
    theta_lo: float = 0.25
    theta_hi: float = 3.00
    eta_lambda: float = 4.00
    lambda_max: float = 8.00
    delta_target: float = 0.12
    c_lambda: float = 1.00
    gamma_probe: float = 0.10
    g_scale: float = 0.01
    max_probe_regions: int = 4
    use_frozen_anchor_partition: bool = True


def extract_policy_features(desc: Dict[str, Any]) -> np.ndarray:
    """Extract normalized 7-D GT-free physical evidence vector phi(R) in [0, 1]^7."""
    sp = desc["spectral"]
    spa = desc["spatial"]
    art = desc["artifact"]
    det = desc["detector"]

    e_mat = float(np.clip(float(sp["median_e_mat"]) / 5.0, 0.0, 1.0))
    eta = float(np.clip(float(sp["median_eta"]), 0.0, 1.0))
    q_c0 = float(det["q_crd0"]) if det.get("q_crd0") is not None else 1.0
    # Log-rank CRD corroboration mapped cleanly into [0, 1]
    crd_sup = float(np.clip(-np.log10(max(q_c0, 1e-4)) / 3.0, 0.0, 1.0))
    edge_exp = float(np.clip(float(spa["edge_explanation"]), 0.0, 1.0))
    rep_score = float(np.clip(float(spa["n_repeated_background"]) / 3.0, 0.0, 1.0))

    area_core = int(spa["area_core"])
    conc3 = float(sp["concentration_3band"])
    rough_d2 = float(sp["roughness_d2"])
    is_impulse = 1.0 if ((area_core <= 2) and (conc3 >= 0.65) and (rough_d2 >= 2.0)) else 0.0

    stripe_e = float(art["stripe_energy_ratio"])
    line_z = float(art["line_bias_z"])
    line_cov = float(art["line_coverage"])
    is_stripe = 1.0 if ((stripe_e >= 0.35) and (line_z >= 4.0) and (line_cov >= 0.40)) else 0.0

    return np.array([e_mat, eta, crd_sup, edge_exp, rep_score, is_impulse, is_stripe], dtype=np.float64)


def project_gkl_box_simplex(
    u: np.ndarray,
    lo: float = 0.25,
    hi: float = 3.00,
    target_sum: float = 7.0,
    n_iters: int = 60,
) -> np.ndarray:
    """Exact generalized KL projection argmin_{theta in Theta} D_GKL(theta || u) via scalar bisection.

    Theta = {theta : sum_j theta_j = target_sum, lo <= theta_j <= hi}.
    Solution satisfies theta_j = clip(c * u_j, lo, hi) for unique c > 0.
    """
    u_pos = np.maximum(np.asarray(u, dtype=np.float64), 1e-12)
    c_lo = lo / float(np.max(u_pos)) * 0.5
    c_hi = hi / float(np.min(u_pos)) * 2.0
    for _ in range(n_iters):
        c_mid = 0.5 * (c_lo + c_hi)
        s = float(np.sum(np.clip(c_mid * u_pos, lo, hi)))
        if s < target_sum:
            c_lo = c_mid
        else:
            c_hi = c_mid
    return np.clip(0.5 * (c_lo + c_hi) * u_pos, lo, hi)


def prior_from_decision(dec: RegionDecision, eps_prior: float = 0.05) -> np.ndarray:
    """Convert discrete Engine D / Engine E decision into smoothed 3-action prior pi_0."""
    base = np.zeros(3, dtype=np.float64)
    if dec.action in (Action.TARGET, Action.POINT_TARGET):
        base[0] = 1.0
    elif dec.action == Action.BACKGROUND:
        base[2] = 1.0
    else:
        base[1] = 1.0
    return (1.0 - eps_prior) * base + (eps_prior / 3.0)


def action_risk_vector(
    region: CandidateRegion,
    w_curr: np.ndarray,
    n_valid: int,
    w_min: float,
    w_max: float,
) -> np.ndarray:
    """Compute normalized pixel-mass incremental risk r_t(R, a) in [0, 1] for a in {a_-, a_0, a_+}."""
    denom = max(float(n_valid) * max(w_max - w_min, 1e-6), 1e-12)
    w_reg = w_curr[region.support_mask]
    # Core pixels move full step; non-core support moves 0.35 weight (matching build_target_weights)
    w_core = w_curr[region.core_mask]
    ring_mask = region.support_mask & (~region.core_mask)
    w_ring = w_curr[ring_mask]

    w_minus_ring = 1.0 - 0.35 * (1.0 - w_min)
    w_plus_ring = 1.0 + 0.35 * (w_max - 1.0)

    r_minus = (float(np.sum(np.abs(w_min - w_core))) + float(np.sum(np.abs(w_minus_ring - w_ring)))) / denom
    r_zero = 0.0
    if w_max <= 1.0 + 1e-9:
        r_plus = float(np.sum(np.abs(1.0 - w_reg))) / denom
    else:
        r_plus = (float(np.sum(np.abs(w_max - w_core))) + float(np.sum(np.abs(w_plus_ring - w_ring)))) / denom
    return np.array([min(r_minus, 1.0), r_zero, min(r_plus, 1.0)], dtype=np.float64)


class OnlineSafePolicy:
    """Primal-Dual Online Mirror-Descent Policy pi_{theta_t, lambda_t}(a | R)."""

    def __init__(self, pcfg: Optional[AdaptivePolicyConfig] = None) -> None:
        self.cfg = pcfg or AdaptivePolicyConfig()
        self.theta = np.ones(7, dtype=np.float64)
        self.lam = 0.0
        self.event_log: List[Dict[str, Any]] = []

    def action_probs(
        self,
        phi: np.ndarray,
        pi0: np.ndarray,
        risk_vec: np.ndarray,
        allow_upweight: bool = True,
    ) -> np.ndarray:
        """Compute pi_{theta, lambda}(a | R) via prior-anchored exponential tilting."""
        psi = COMPAT_V * phi[None, :]  # (3, 7)
        logits = np.log(np.maximum(pi0, 1e-12)) + self.cfg.kappa * (psi @ (self.theta - 1.0)) - self.lam * risk_vec
        if not allow_upweight:
            # Collapse a_+ mass cleanly into neutral a_0 when w_max <= 1
            logits[2] = -1e9
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs /= float(np.sum(probs))
        return probs

    def damped_gamma(self, gamma_base: float) -> float:
        """Adaptive dual-controlled step damping gamma_k(lambda_k) = gamma_base / (1 + c_lambda * lambda_k)."""
        return float(gamma_base / (1.0 + self.cfg.c_lambda * self.lam))

    def update_primal_omd(
        self,
        feedback_records: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        allow_upweight: bool = True,
    ) -> Dict[str, float]:
        """Projected Online Mirror Descent (Exponentiated Gradient) update on theta.

        feedback_records: list of (phi, pi0, risk_vec, Q_vec) where Q_vec in [-1, 1]^3.
        """
        if not feedback_records:
            return {"delta_theta_l1": 0.0, "mean_kl_pi": 0.0}

        n_rec = len(feedback_records)
        alpha = 1.0 / n_rec
        grad = np.zeros(7, dtype=np.float64)
        old_probs_list: List[np.ndarray] = []

        for phi, pi0, risk_vec, q_vec in feedback_records:
            probs = self.action_probs(phi, pi0, risk_vec, allow_upweight=allow_upweight)
            old_probs_list.append(probs)
            psi = COMPAT_V * phi[None, :]  # (3, 7)
            psi_bar = probs @ psi  # (7,)
            for a_idx in range(3):
                grad += alpha * self.cfg.kappa * probs[a_idx] * q_vec[a_idx] * (psi[a_idx] - psi_bar)

        # KL regularization toward uniform trust 1/7
        grad -= (self.cfg.zeta_kl / 7.0) * (np.log(np.maximum(self.theta, 1e-12)) + 1.0)
        grad_clipped = np.clip(grad, -1.0, 1.0)

        theta_old = self.theta.copy()
        u_next = self.theta * np.exp(self.cfg.eta_theta * grad_clipped)
        self.theta = project_gkl_box_simplex(
            u_next, lo=self.cfg.theta_lo, hi=self.cfg.theta_hi, target_sum=7.0
        )

        # Measure policy KL divergence after update
        kls: List[float] = []
        for (phi, pi0, risk_vec, _), p_old in zip(feedback_records, old_probs_list):
            p_new = self.action_probs(phi, pi0, risk_vec, allow_upweight=allow_upweight)
            kl = float(np.sum(p_new * np.log(np.maximum(p_new, 1e-12) / np.maximum(p_old, 1e-12))))
            kls.append(max(kl, 0.0))

        return {
            "delta_theta_l1": float(np.sum(np.abs(self.theta - theta_old))),
            "mean_kl_pi": float(np.mean(kls)) if kls else 0.0,
        }

    def update_dual(self, delta_trial: float) -> float:
        """Projected dual ascent on observed trial covariance drift delta_A^(k)."""
        lam_next = self.lam + self.cfg.eta_lambda * (float(delta_trial) - self.cfg.delta_target)
        self.lam = float(np.clip(lam_next, 0.0, self.cfg.lambda_max))
        return self.lam


def build_adaptive_target_weights(
    shape: Tuple[int, int],
    regions: List[CandidateRegion],
    probs_map: Dict[str, np.ndarray],
    decisions_map: Dict[str, RegionDecision],
    w_curr: np.ndarray,
    w_min: float,
    w_max: float,
) -> np.ndarray:
    """Translate continuous adaptive policy distribution pi_{theta, lambda}(a|R) into target pixel weights.

    Preserves ARTIFACT freeze at 1.0 and conservative overlap resolution.
    """
    h, w_dim = shape
    down_target = np.ones((h, w_dim), dtype=np.float64)
    up_target = np.ones((h, w_dim), dtype=np.float64)
    has_down = np.zeros((h, w_dim), dtype=bool)
    has_up = np.zeros((h, w_dim), dtype=bool)
    frozen_art = np.zeros((h, w_dim), dtype=bool)

    for r in regions:
        dec = decisions_map[r.region_id]
        if dec.action == Action.ARTIFACT:
            frozen_art |= r.support_mask
            continue

        p_minus, p_zero, p_plus = probs_map[r.region_id]
        w_minus_eff = 0.60 if dec.action == Action.POINT_TARGET else w_min
        # Expected target weight on core under pi_{theta, lambda}
        w_core_exp = p_minus * w_minus_eff + p_zero * 1.0 + p_plus * w_max
        if w_core_exp < 0.995:
            ring_val = 1.0 - 0.35 * (1.0 - w_core_exp)
            down_target[r.core_mask] = np.minimum(down_target[r.core_mask], w_core_exp)
            ring = r.support_mask & (~r.core_mask)
            down_target[ring] = np.minimum(down_target[ring], ring_val)
            has_down |= r.support_mask
        elif w_core_exp > 1.005 and w_max > 1.0:
            ring_val = 1.0 + 0.35 * (w_core_exp - 1.0)
            up_target[r.core_mask] = np.maximum(up_target[r.core_mask], w_core_exp)
            ring = r.support_mask & (~r.core_mask)
            up_target[ring] = np.maximum(up_target[ring], ring_val)
            has_up |= r.support_mask

    w_hat = np.ones((h, w_dim), dtype=np.float64)
    only_down = has_down & (~has_up) & (~frozen_art)
    only_up = has_up & (~has_down) & (~frozen_art)
    w_hat[only_down] = down_target[only_down]
    w_hat[only_up] = up_target[only_up]
    return w_hat


def run_psr_adaptive_grx(
    scene: SceneData,
    backend: DecisionBackend,
    cfg: Optional[PSRConfig] = None,
    policy_cfg: Optional[AdaptivePolicyConfig] = None,
    auxiliary_crd_scores: Optional[np.ndarray] = None,
    decision_corruptor: Optional[Callable[[List[RegionDecision], int], List[RegionDecision]]] = None,
) -> PSRRunResult:
    """Run PSR-Agent on GRX with Primal-Dual Online Test-Time Safe Policy Adaptation.

    Performs two online feedback updates per round:
    (1) Within-round Counterfactual Probe update -> (theta_{t+1/2}, lambda_{t+1/2})
    (2) Across-round Paired Shadow Refit update  -> (theta_{t+1}, lambda_{t+1})
    Evaluates Gate 2 on a frozen baseline review partition P_* (Theorem 1 Part iii)
    while retaining exact Gate 1, weight budgets, and Proposition 3 rank projection.
    """
    cfg = cfg or PSRConfig()
    pcfg = policy_cfg or AdaptivePolicyConfig()
    h, w_dim, _ = scene.cube.shape
    valid = scene.valid_pixel_mask
    n_valid = int(np.sum(valid))

    ctx = build_scene_evidence_context(scene)
    w_curr = np.ones((h, w_dim), dtype=np.float64)
    state0: GRXState = fit_weighted_grx(scene.cube, weights=w_curr, valid_mask=valid, rho=cfg.rho)
    t_fixed = state0.shrinkage_target
    state_curr = state0

    init_regions = propose_regions(
        state0.scores, valid, reference_score=state0.scores, auxiliary_score=auxiliary_crd_scores
    )
    init_cand_mask = np.zeros((h, w_dim), dtype=bool)
    for r in init_regions:
        init_cand_mask |= r.support_mask

    policy = OnlineSafePolicy(pcfg)
    n_accepted = 0
    n_rollbacks = 0
    enhanced_accepted = 0
    total_api_calls = 0
    trace: List[Dict[str, Any]] = []

    # Frozen baseline review partition P_* (constructed at t=0 from GT-free prior)
    anchor_regions: Optional[List[CandidateRegion]] = None
    anchor_dec_map: Optional[Dict[str, RegionDecision]] = None

    for it in range(cfg.max_outer_iters):
        regions = (
            init_regions
            if it == 0
            else propose_regions(
                state_curr.scores,
                valid,
                reference_score=state0.scores,
                auxiliary_score=auxiliary_crd_scores,
            )
        )
        if not regions:
            trace.append({"iter": it, "status": "NO_CANDIDATES"})
            break

        descs = extract_region_descriptors(
            scene,
            ctx,
            regions,
            primary_score=state_curr.scores,
            grx0_score=state0.scores,
            crd0_score=auxiliary_crd_scores,
        )
        desc_map = {d["region_id"]: d for d in descs}

        # Obtain Engine D / cached Engine E prior decisions
        decisions, meta1 = backend.decide_batch(descs, iteration=it, stage="INITIAL")
        total_api_calls += int(meta1.get("api_calls", 0))

        # Preserve Engine E's cached probe-to-review trajectory if QUERY was emitted
        query_ids = [d.region_id for d in decisions if d.action == Action.QUERY][:4]
        if query_ids and cfg.enable_probe:
            reg_map = {r.region_id: r for r in regions}
            q_curr_map = compute_tail_probability(state_curr.scores, valid)
            probe_res: Dict[str, Dict[str, Any]] = {}
            for rid in query_ids:
                if rid not in reg_map:
                    continue
                qr = reg_map[rid]
                w_probe = np.clip(w_curr + 0.25 * qr.core_mask.astype(np.float64), cfg.w_min, 1.5)
                st_probe = fit_weighted_grx(
                    scene.cube, weights=w_probe, valid_mask=valid, rho=cfg.rho, shrinkage_target=t_fixed
                )
                cert_p = proposition2_whitened_drift_certificate(state0, st_probe)
                q_p_map = compute_tail_probability(st_probe.scores, valid)
                u_before = _region_utility(qr, q_curr_map)
                u_after = _region_utility(qr, q_p_map)
                other_deltas = [
                    _region_utility(orr, q_p_map) - _region_utility(orr, q_curr_map)
                    for orr in regions
                    if orr.region_id != qr.region_id
                ]
                probe_res[rid] = {
                    "self_utility_delta": round(u_after - u_before, 4),
                    "other_regions_mean_delta": round(float(np.mean(other_deltas)), 4) if other_deltas else 0.0,
                    "delta_A": round(cert_p["delta_t"], 4),
                    "delta_mu": round(cert_p["h_t"], 4),
                    "max_rank_drop": compute_rank_drop(state0.scores, st_probe.scores),
                }
            decisions, meta2 = backend.decide_batch(
                descs, iteration=it, stage="REVIEW", probe_results=probe_res
            )
            total_api_calls += int(meta2.get("api_calls", 0))
        elif query_ids and not cfg.enable_probe:
            decisions = [
                RegionDecision(d.region_id, Action.ABSTAIN, ["CONFLICTING_EVIDENCE"], d.evidence_refs)
                if d.action == Action.QUERY
                else d
                for d in decisions
            ]

        if decision_corruptor is not None:
            decisions = decision_corruptor(decisions, it)

        dec_map = {d.region_id: d for d in decisions}
        if anchor_regions is None and pcfg.use_frozen_anchor_partition:
            anchor_regions = list(regions)
            anchor_dec_map = dict(dec_map)

        eval_regions = anchor_regions if (pcfg.use_frozen_anchor_partition and anchor_regions is not None) else regions
        eval_dec_map = anchor_dec_map if (pcfg.use_frozen_anchor_partition and anchor_dec_map is not None) else dec_map

        has_action = any(
            d.action in (Action.TARGET, Action.POINT_TARGET, Action.BACKGROUND)
            for d in dec_map.values()
        )
        if not has_action:
            trace.append({"iter": it, "status": "NO_ACTION", "theta": policy.theta.tolist(), "lam": policy.lam})
            break

        # Precompute 7-D features, priors, and pixel-mass risks
        phi_map = {r.region_id: extract_policy_features(desc_map[r.region_id]) for r in regions}
        pi0_map = {r.region_id: prior_from_decision(dec_map[r.region_id], pcfg.eps_prior) for r in regions}
        risk_map = {r.region_id: action_risk_vector(r, w_curr, n_valid, cfg.w_min, cfg.w_max) for r in regions}

        q_curr = compute_tail_probability(state_curr.scores, valid)
        j_curr, u_curr = _global_evidence_utility(eval_regions, eval_dec_map, q_curr)

        # --- FEEDBACK EVENT 1: Within-Round Counterfactual Probes (top actionable regions) ---
        actionable = [
            r for r in regions if dec_map[r.region_id].action in (Action.TARGET, Action.POINT_TARGET, Action.BACKGROUND)
        ]
        # Deterministic shortlist ranked by covered pixel area (largest mass first)
        shortlist = sorted(actionable, key=lambda r: (-int(np.sum(r.support_mask)), r.region_id))[: pcfg.max_probe_regions]

        probe_feedback: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        max_probe_delta = 0.0
        for r in shortlist:
            rid = r.region_id
            q_vec = np.zeros(3, dtype=np.float64)
            # Test a_- (downweight) and a_+ (upweight if enabled) via fast localized GRX probe
            test_actions = [0, 2] if (cfg.enable_paired_enhancement and cfg.w_max > 1.0) else [0]
            for a_idx in test_actions:
                w_hat_single = np.ones((h, w_dim), dtype=np.float64)
                if a_idx == 0:
                    w_hat_single[r.core_mask] = cfg.w_min
                    ring = r.support_mask & (~r.core_mask)
                    w_hat_single[ring] = 1.0 - 0.35 * (1.0 - cfg.w_min)
                else:
                    w_hat_single[r.core_mask] = cfg.w_max
                    ring = r.support_mask & (~r.core_mask)
                    w_hat_single[ring] = 1.0 + 0.35 * (cfg.w_max - 1.0)

                w_pr = apply_damped_budgeted_update(
                    w_curr, w_hat_single, pcfg.gamma_probe, cfg, w_max_override=cfg.w_max
                )
                st_pr = fit_weighted_grx(
                    scene.cube, weights=w_pr, valid_mask=valid, rho=cfg.rho, shrinkage_target=t_fixed
                )
                cert_pr = proposition2_whitened_drift_certificate(state0, st_pr)
                max_probe_delta = max(max_probe_delta, float(cert_pr["delta_t"]))

                q_pr = compute_tail_probability(st_pr.scores, valid)
                j_pr, _ = _global_evidence_utility(eval_regions, eval_dec_map, q_pr)
                gain = j_pr - j_curr
                pen_h = max(float(cert_pr["h_t"]) / cfg.max_delta_mu - 1.0, 0.0)
                pen_d = max(float(cert_pr["delta_t"]) / cfg.max_delta_a - 1.0, 0.0)
                q_vec[a_idx] = float(np.clip(np.clip(gain / pcfg.g_scale, -1.0, 1.0) - pen_h - pen_d, -1.0, 1.0))

            probe_feedback.append((phi_map[rid], pi0_map[rid], risk_map[rid], q_vec))

        probe_diag = policy.update_primal_omd(
            probe_feedback, allow_upweight=(cfg.enable_paired_enhancement and cfg.w_max > 1.0)
        )
        if shortlist:
            policy.update_dual(max_probe_delta)

        # --- BUILD ADAPTIVE POLICY ACTION DISTRIBUTION & PAIRED SHADOW CANDIDATES ---
        allow_up = cfg.enable_paired_enhancement and (cfg.w_max > 1.0)
        probs_c = {
            r.region_id: policy.action_probs(phi_map[r.region_id], pi0_map[r.region_id], risk_map[r.region_id], allow_upweight=False)
            for r in regions
        }
        probs_b = {
            r.region_id: policy.action_probs(phi_map[r.region_id], pi0_map[r.region_id], risk_map[r.region_id], allow_upweight=allow_up)
            for r in regions
        }
        w_hat_adapt_c = build_adaptive_target_weights((h, w_dim), regions, probs_c, dec_map, w_curr, cfg.w_min, w_max=1.0)
        w_hat_adapt_b = build_adaptive_target_weights((h, w_dim), regions, probs_b, dec_map, w_curr, cfg.w_min, w_max=cfg.w_max)
        # Static control target for paired shadow advantage contrast
        w_hat_static_c = build_target_weights((h, w_dim), regions, dec_map, cfg.w_min, w_max=1.0)

        def _eval_candidate(w_trial: np.ndarray) -> Tuple[bool, GRXState, Dict[str, float], float, Dict[str, float]]:
            neff = compute_kish_neff(w_trial)
            st = fit_weighted_grx(
                scene.cube, weights=w_trial, valid_mask=valid, rho=cfg.rho, shrinkage_target=t_fixed
            )
            cert = proposition2_whitened_drift_certificate(state0, st)
            q_tr = compute_tail_probability(st.scores, valid)
            j_tr, u_tr = _global_evidence_utility(eval_regions, eval_dec_map, q_tr)

            gate1 = (
                cert["certificate_valid"]
                and (cert["delta_t"] <= cfg.max_delta_a)
                and (cert["h_t"] <= cfg.max_delta_mu)
                and (neff >= cfg.min_neff_ratio * n_valid)
            )
            h_drops = [
                u_tr[r.region_id] - u_curr[r.region_id]
                for r in eval_regions
                if eval_dec_map[r.region_id].action in (Action.TARGET, Action.POINT_TARGET)
            ]
            f_rises = [
                u_tr[r.region_id] - u_curr[r.region_id]
                for r in eval_regions
                if eval_dec_map[r.region_id].action in (Action.BACKGROUND, Action.ARTIFACT)
            ]
            unk_rises = [
                u_tr[r.region_id] - u_curr[r.region_id]
                for r in eval_regions
                if eval_dec_map[r.region_id].action == Action.ABSTAIN
            ]
            gate2 = (
                (j_tr - j_curr >= cfg.min_utility_gain)
                and (min(h_drops, default=0.0) >= -cfg.max_target_utility_drop)
                and (max(f_rises, default=0.0) <= cfg.max_fa_utility_rise)
                and (max(unk_rises, default=0.0) <= cfg.max_unknown_utility_rise)
            )
            return (gate1 and gate2), st, cert, j_tr, u_tr

        # Adaptive dual-damped backtracking schedule
        accepted_this_iter = False
        shadow_delta_obs = 0.0
        shadow_adv_obs = 0.0
        chosen_tag = "ROLLBACK"

        for gamma_base in cfg.gammas:
            gamma_eff = policy.damped_gamma(gamma_base)
            w_c = apply_damped_budgeted_update(w_curr, w_hat_adapt_c, gamma_eff, cfg, w_max_override=1.0)
            ok_c, st_c, cert_c, j_c, u_c = _eval_candidate(w_c)

            # Paired control (static conservative) for shadow advantage calculation
            w_ctrl = apply_damped_budgeted_update(w_curr, w_hat_static_c, gamma_eff, cfg, w_max_override=1.0)
            ok_ctrl, st_ctrl, cert_ctrl, j_ctrl, _ = _eval_candidate(w_ctrl)

            chosen = None
            has_bg = allow_up and np.any(w_hat_adapt_b > 1.005)
            if has_bg:
                w_b = apply_damped_budgeted_update(w_curr, w_hat_adapt_b, gamma_eff, cfg, w_max_override=cfg.w_max)
                ok_b, st_b, cert_b, j_b, u_b = _eval_candidate(w_b)
                shadow_delta_obs = max(float(cert_c["delta_t"]), float(cert_b["delta_t"]))
                if ok_b:
                    fa_ids = [
                        r.region_id for r in eval_regions
                        if eval_dec_map[r.region_id].action in (Action.BACKGROUND, Action.ARTIFACT)
                    ]
                    fa_b = float(np.mean([u_b[rid] for rid in fa_ids])) if fa_ids else 0.0
                    fa_c = float(np.mean([u_c[rid] for rid in fa_ids])) if fa_ids else 0.0
                    if (not ok_c) or ((j_b >= j_c + 0.001) and (fa_b <= fa_c)):
                        chosen = ("B_ADAPT_ENHANCED", w_b, st_b, cert_b, j_b)
            else:
                shadow_delta_obs = float(cert_c["delta_t"])

            if chosen is None and ok_c:
                chosen = ("C_ADAPT_CONSERVATIVE", w_c, st_c, cert_c, j_c)

            # Fallback to paired static control if adaptive candidate failed but static passed
            if chosen is None and ok_ctrl:
                chosen = ("C_STATIC_FALLBACK", w_ctrl, st_ctrl, cert_ctrl, j_ctrl)

            # Shadow advantage: adaptive vs static control
            best_adapt_j = chosen[4] if (chosen is not None and "ADAPT" in chosen[0]) else (j_c if ok_c else j_curr - pcfg.g_scale)
            shadow_adv_obs = float(np.clip((best_adapt_j - j_ctrl) / pcfg.g_scale, -1.0, 1.0))

            if chosen is not None:
                chosen_tag, w_next, st_next, cert_next, j_next = chosen
                w_curr = w_next
                state_curr = st_next
                n_accepted += 1
                if "ENHANCED" in chosen_tag:
                    enhanced_accepted += 1
                accepted_this_iter = True
                break
            else:
                # Dual safety update reacts immediately even to rejected high-drift trials
                policy.update_dual(shadow_delta_obs)

        # --- FEEDBACK EVENT 2: Across-Round Paired Shadow Policy Update ---
        shadow_fb: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for r in shortlist:
            rid = r.region_id
            a_adapt = int(np.argmax(probs_b[rid] if allow_up else probs_c[rid]))
            a_static = int(np.argmax(pi0_map[rid]))
            q_sh = np.zeros(3, dtype=np.float64)
            q_sh[a_adapt] += shadow_adv_obs
            q_sh[a_static] -= shadow_adv_obs
            q_sh = np.clip(q_sh, -1.0, 1.0)
            shadow_fb.append((phi_map[rid], pi0_map[rid], risk_map[rid], q_sh))

        shadow_diag = policy.update_primal_omd(shadow_fb, allow_upweight=allow_up)
        policy.update_dual(shadow_delta_obs)

        trace.append(
            {
                "iter": it,
                "status": f"ACCEPTED_{chosen_tag}" if accepted_this_iter else "ROLLBACK_STOP",
                "theta": [round(float(v), 4) for v in policy.theta],
                "lam": round(float(policy.lam), 4),
                "gamma_eff": round(float(policy.damped_gamma(cfg.gammas[0])), 4),
                "probe_delta_theta_l1": round(probe_diag["delta_theta_l1"], 4),
                "shadow_delta_theta_l1": round(shadow_diag["delta_theta_l1"], 4),
                "probe_kl_pi": round(probe_diag["mean_kl_pi"], 5),
                "shadow_kl_pi": round(shadow_diag["mean_kl_pi"], 5),
                "shadow_delta_a": round(shadow_delta_obs, 4),
                "shadow_adv": round(shadow_adv_obs, 4),
            }
        )

        if not accepted_this_iter:
            n_rollbacks += 1
            break

    final_cert = proposition2_whitened_drift_certificate(state0, state_curr)
    cert_exp = certified_rank_projection(state0.scores, state_curr.scores, mode="exploration")
    cert_strict = certified_rank_projection(state0.scores, state_curr.scores, mode="strict")

    return PSRRunResult(
        initial_scores=state0.scores,
        final_raw_scores=state_curr.scores,
        cert_explore=cert_exp,
        cert_strict=cert_strict,
        final_weights=w_curr,
        initial_candidate_mask=init_cand_mask,
        n_accepted=n_accepted,
        n_rollbacks=n_rollbacks,
        enhanced_accepted_count=enhanced_accepted,
        total_api_calls=total_api_calls,
        drift_certificate=final_cert,
        trace=trace,
    )
