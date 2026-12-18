"""PSR-Agent Dual Closed-Loop Controller with 4-Layer Validation Gate & Rollback."""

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
    SceneEvidenceContext,
    build_scene_evidence_context,
    extract_region_descriptors,
)
from src.physics.proposal import (
    CandidateRegion,
    compute_tail_probability,
    propose_regions,
)
from src.purification.rank_projection import (
    RankProjectionResult,
    certified_rank_projection,
    compute_rank_drop,
)


@dataclass
class PSRConfig:
    max_outer_iters: int = 3
    w_min: float = 0.25
    w_max: float = 1.50  # 1.00 = Conservative (C), 1.50 = Bounded Enhanced (B)
    enable_paired_enhancement: bool = True
    enable_probe: bool = True
    gammas: Tuple[float, ...] = (0.5, 0.25, 0.125)
    budget_m_minus: float = 0.015
    budget_m_plus: float = 0.008
    min_neff_ratio: float = 0.96
    max_delta_a: float = 0.25
    max_delta_mu: float = 0.10
    min_utility_gain: float = 0.001
    max_target_utility_drop: float = 0.03
    max_fa_utility_rise: float = 0.02
    max_unknown_utility_rise: float = 0.10
    rho: float = 0.01


@dataclass
class PSRRunResult:
    initial_scores: np.ndarray
    final_raw_scores: np.ndarray
    cert_explore: RankProjectionResult
    cert_strict: RankProjectionResult
    final_weights: np.ndarray
    initial_candidate_mask: np.ndarray
    n_accepted: int
    n_rollbacks: int
    enhanced_accepted_count: int
    total_api_calls: int
    drift_certificate: Dict[str, float]
    trace: List[Dict[str, Any]] = field(default_factory=list)


def _region_utility(
    region: CandidateRegion,
    q_map: np.ndarray,
) -> float:
    """Low-FPR ranking utility U(R, S) = 0.8 * U_0.01 + 0.2 * U_0.05 on core pixels."""
    q_core = q_map[region.core_mask]
    u01 = float(np.mean(np.maximum(1.0 - q_core / 0.01, 0.0)))
    u05 = float(np.mean(np.maximum(1.0 - q_core / 0.05, 0.0)))
    return 0.8 * u01 + 0.2 * u05


def _global_evidence_utility(
    regions: List[CandidateRegion],
    decisions_map: Dict[str, RegionDecision],
    q_map: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    h_vals: List[float] = []
    f_vals: List[float] = []
    per_r: Dict[str, float] = {}

    for r in regions:
        u = _region_utility(r, q_map)
        per_r[r.region_id] = u
        act = decisions_map[r.region_id].action
        if act in (Action.TARGET, Action.POINT_TARGET):
            h_vals.append(u)
        elif act in (Action.BACKGROUND, Action.ARTIFACT):
            f_vals.append(u)

    if not h_vals and not f_vals:
        return 0.0, per_r

    h_mean = float(np.mean(h_vals)) if h_vals else 0.0
    f_mean = float(np.mean(f_vals)) if f_vals else 0.0
    return h_mean - 0.8 * f_mean, per_r


def build_target_weights(
    shape: Tuple[int, int],
    regions: List[CandidateRegion],
    decisions_map: Dict[str, RegionDecision],
    w_min: float,
    w_max: float,
) -> np.ndarray:
    """Convert discrete region actions into bounded absolute pixel target weights w_hat."""
    h, w_dim = shape
    # Track per-pixel candidate targets to resolve overlaps conservatively
    down_target = np.ones((h, w_dim), dtype=np.float64)
    up_target = np.ones((h, w_dim), dtype=np.float64)
    has_down = np.zeros((h, w_dim), dtype=bool)
    has_up = np.zeros((h, w_dim), dtype=bool)
    has_art = np.zeros((h, w_dim), dtype=bool)

    for reg in regions:
        act = decisions_map[reg.region_id].action
        soft = np.zeros((h, w_dim), dtype=np.float64)
        soft[reg.support_mask] = 0.35
        soft[reg.core_mask] = 1.0

        if act == Action.TARGET:
            v_r = w_min  # 0.25
            cand = 1.0 + soft * (v_r - 1.0)
            mask = soft > 0
            # Conservative overlap: closer to 1.0 -> max of two <1 values
            down_target[mask] = np.where(has_down[mask], np.maximum(down_target[mask], cand[mask]), cand[mask])
            has_down[mask] = True
        elif act == Action.POINT_TARGET:
            v_r = max(w_min, 0.60)
            cand = 1.0 + soft * (v_r - 1.0)
            mask = soft > 0
            down_target[mask] = np.where(has_down[mask], np.maximum(down_target[mask], cand[mask]), cand[mask])
            has_down[mask] = True
        elif act == Action.BACKGROUND and w_max > 1.0:
            v_r = w_max
            cand = 1.0 + soft * (v_r - 1.0)
            mask = soft > 0
            # Conservative overlap: closer to 1.0 -> min of two >1 values
            up_target[mask] = np.where(has_up[mask], np.minimum(up_target[mask], cand[mask]), cand[mask])
            has_up[mask] = True
        elif act == Action.ARTIFACT:
            has_art[reg.support_mask] = True

    w_hat = np.ones((h, w_dim), dtype=np.float64)
    only_down = has_down & (~has_up) & (~has_art)
    only_up = has_up & (~has_down) & (~has_art)
    w_hat[only_down] = down_target[only_down]
    w_hat[only_up] = up_target[only_up]
    return w_hat


def apply_damped_budgeted_update(
    w_curr: np.ndarray,
    w_hat: np.ndarray,
    gamma: float,
    cfg: PSRConfig,
    w_max_override: Optional[float] = None,
) -> np.ndarray:
    """Damped update toward absolute target w_hat with global M_-, M_+, and N_eff budgets."""
    w_hi = cfg.w_max if w_max_override is None else w_max_override
    w_trial = np.clip((1.0 - gamma) * w_curr + gamma * w_hat, cfg.w_min, w_hi)

    n = w_trial.size
    neg_dev = np.maximum(1.0 - w_trial, 0.0)
    pos_dev = np.maximum(w_trial - 1.0, 0.0)

    m_minus = float(np.mean(neg_dev))
    m_plus = float(np.mean(pos_dev))

    if m_minus > cfg.budget_m_minus and m_minus > 1e-12:
        neg_dev *= cfg.budget_m_minus / m_minus
    if m_plus > cfg.budget_m_plus and m_plus > 1e-12:
        pos_dev *= cfg.budget_m_plus / m_plus

    w_budgeted = 1.0 - neg_dev + pos_dev
    return np.clip(w_budgeted, cfg.w_min, w_hi)


def run_psr_grx(
    scene: SceneData,
    backend: DecisionBackend,
    cfg: Optional[PSRConfig] = None,
    auxiliary_crd_scores: Optional[np.ndarray] = None,
    enable_validation_gate: bool = True,
) -> PSRRunResult:
    """Execute full PSR-Agent Safeguarded Iterative Background Purification on GRX."""
    cfg = cfg or PSRConfig()
    h, w_dim, _ = scene.cube.shape
    valid = scene.valid_pixel_mask
    n_valid = int(np.sum(valid))

    ctx: SceneEvidenceContext = build_scene_evidence_context(scene)

    w_curr = np.ones((h, w_dim), dtype=np.float64)
    state_0: GRXState = fit_weighted_grx(scene.cube, weights=w_curr, valid_mask=valid, rho=cfg.rho)
    t_frozen = state_0.shrinkage_target
    state_curr = state_0

    init_regions = propose_regions(
        state_0.scores,
        valid,
        reference_score=state_0.scores,
        auxiliary_score=auxiliary_crd_scores,
    )
    init_cand_mask = np.zeros((h, w_dim), dtype=bool)
    for r in init_regions:
        init_cand_mask |= r.support_mask

    trace: List[Dict[str, Any]] = []
    n_accepted = 0
    n_rollbacks = 0
    enhanced_accepted = 0
    total_api_calls = 0

    for it in range(cfg.max_outer_iters):
        regions = (
            init_regions
            if it == 0
            else propose_regions(
                state_curr.scores,
                valid,
                reference_score=state_0.scores,
                auxiliary_score=auxiliary_crd_scores,
            )
        )
        if not regions:
            break

        descriptors = extract_region_descriptors(
            scene,
            ctx,
            regions,
            primary_score=state_curr.scores,
            grx0_score=state_0.scores,
            crd0_score=auxiliary_crd_scores,
        )

        # Stage 1: Initial batch decision
        decs, meta_init = backend.decide_batch(descriptors, iteration=it, stage="INITIAL")
        total_api_calls += int(meta_init.get("api_calls", 0))
        dec_map = {d.region_id: d for d in decs}

        # Optional Stage 2: Active follow-up PROBE_BACKGROUND if requested by LLM Agent
        query_regions = [r for r in regions if dec_map[r.region_id].action == Action.QUERY][:4]
        if query_regions and cfg.enable_probe:
            q_curr_map = compute_tail_probability(state_curr.scores, valid)
            probe_results: Dict[str, Dict[str, Any]] = {}
            for qr in query_regions:
                # Counterfactual local background probe: w_probe = w_curr + 0.25 * core_mask
                w_probe = np.clip(w_curr + 0.25 * qr.core_mask.astype(np.float64), cfg.w_min, 1.5)
                st_probe = fit_weighted_grx(
                    scene.cube,
                    weights=w_probe,
                    valid_mask=valid,
                    rho=cfg.rho,
                    shrinkage_target=t_frozen,
                )
                cert_p = proposition2_whitened_drift_certificate(state_0, st_probe)
                q_p_map = compute_tail_probability(st_probe.scores, valid)
                u_before = _region_utility(qr, q_curr_map)
                u_after = _region_utility(qr, q_p_map)
                # Impact on other top regions
                other_deltas = [
                    _region_utility(orr, q_p_map) - _region_utility(orr, q_curr_map)
                    for orr in regions
                    if orr.region_id != qr.region_id
                ]
                probe_results[qr.region_id] = {
                    "self_utility_delta": round(u_after - u_before, 4),
                    "other_regions_mean_delta": round(float(np.mean(other_deltas)), 4)
                    if other_deltas
                    else 0.0,
                    "delta_A": round(cert_p["delta_t"], 4),
                    "delta_mu": round(cert_p["h_t"], 4),
                    "max_rank_drop": compute_rank_drop(state_0.scores, st_probe.scores),
                }
            decs_rev, meta_rev = backend.decide_batch(
                descriptors, iteration=it, stage="REVIEW", probe_results=probe_results
            )
            total_api_calls += int(meta_rev.get("api_calls", 0))
            dec_map = {d.region_id: d for d in decs_rev}

        # Check if any non-trivial intervention is proposed
        has_action = any(
            d.action in (Action.TARGET, Action.POINT_TARGET, Action.BACKGROUND)
            for d in dec_map.values()
        )
        if not has_action:
            trace.append({"iter": it, "status": "NO_ACTION", "actions": {k: v.action.value for k, v in dec_map.items()}})
            break

        w_hat_c = build_target_weights((h, w_dim), regions, dec_map, cfg.w_min, w_max=1.0)
        w_hat_b = build_target_weights((h, w_dim), regions, dec_map, cfg.w_min, w_max=cfg.w_max)

        q_curr = compute_tail_probability(state_curr.scores, valid)
        j_curr, u_curr = _global_evidence_utility(regions, dec_map, q_curr)

        accepted_this_iter = False
        iter_log: Dict[str, Any] = {
            "iter": it,
            "actions": {k: v.action.value for k, v in dec_map.items()},
            "attempts": [],
        }

        for gamma in cfg.gammas:
            # Conservative trial C
            w_trial_c = apply_damped_budgeted_update(w_curr, w_hat_c, gamma, cfg, w_max_override=1.0)
            st_c = fit_weighted_grx(
                scene.cube, weights=w_trial_c, valid_mask=valid, rho=cfg.rho, shrinkage_target=t_frozen
            )
            cert_c = proposition2_whitened_drift_certificate(state_0, st_c)
            q_c = compute_tail_probability(st_c.scores, valid)
            j_c, u_c = _global_evidence_utility(regions, dec_map, q_c)

            gate1_c = (
                cert_c["certificate_valid"]
                and cert_c["delta_t"] <= cfg.max_delta_a
                and cert_c["h_t"] <= cfg.max_delta_mu
                and st_c.n_eff >= cfg.min_neff_ratio * n_valid
            )

            h_drops_c = [
                u_c[r.region_id] - u_curr[r.region_id]
                for r in regions
                if dec_map[r.region_id].action in (Action.TARGET, Action.POINT_TARGET)
            ]
            f_rises_c = [
                u_c[r.region_id] - u_curr[r.region_id]
                for r in regions
                if dec_map[r.region_id].action in (Action.BACKGROUND, Action.ARTIFACT)
            ]
            u_rises_c = [
                u_c[r.region_id] - u_curr[r.region_id]
                for r in regions
                if dec_map[r.region_id].action == Action.ABSTAIN
            ]

            gate2_c = (
                (j_c - j_curr >= cfg.min_utility_gain)
                and (min(h_drops_c, default=0.0) >= -cfg.max_target_utility_drop)
                and (max(f_rises_c, default=0.0) <= cfg.max_fa_utility_rise)
                and (max(u_rises_c, default=0.0) <= cfg.max_unknown_utility_rise)
            )

            # Paired Counterfactual Background Enhancement (Gate 3): evaluate B vs C
            chosen_mode = None
            chosen_w = None
            chosen_st = None
            chosen_cert = None

            has_bg_up = cfg.enable_paired_enhancement and (cfg.w_max > 1.0) and np.any(w_hat_b > 1.0)
            gate1_b = False
            gate2_b = False
            gate3_b = False
            j_b = j_c

            if has_bg_up:
                w_trial_b = apply_damped_budgeted_update(
                    w_curr, w_hat_b, gamma, cfg, w_max_override=cfg.w_max
                )
                st_b = fit_weighted_grx(
                    scene.cube,
                    weights=w_trial_b,
                    valid_mask=valid,
                    rho=cfg.rho,
                    shrinkage_target=t_frozen,
                )
                cert_b = proposition2_whitened_drift_certificate(state_0, st_b)
                q_b = compute_tail_probability(st_b.scores, valid)
                j_b, u_b = _global_evidence_utility(regions, dec_map, q_b)

                gate1_b = (
                    cert_b["certificate_valid"]
                    and cert_b["delta_t"] <= cfg.max_delta_a
                    and cert_b["h_t"] <= cfg.max_delta_mu
                    and st_b.n_eff >= cfg.min_neff_ratio * n_valid
                )
                h_drops_b = [
                    u_b[r.region_id] - u_curr[r.region_id]
                    for r in regions
                    if dec_map[r.region_id].action in (Action.TARGET, Action.POINT_TARGET)
                ]
                f_rises_b = [
                    u_b[r.region_id] - u_curr[r.region_id]
                    for r in regions
                    if dec_map[r.region_id].action in (Action.BACKGROUND, Action.ARTIFACT)
                ]
                u_rises_b = [
                    u_b[r.region_id] - u_curr[r.region_id]
                    for r in regions
                    if dec_map[r.region_id].action == Action.ABSTAIN
                ]
                gate2_b = (
                    (j_b - j_curr >= cfg.min_utility_gain)
                    and (min(h_drops_b, default=0.0) >= -cfg.max_target_utility_drop)
                    and (max(f_rises_b, default=0.0) <= cfg.max_fa_utility_rise)
                    and (max(u_rises_b, default=0.0) <= cfg.max_unknown_utility_rise)
                )

                # Paired counterfactual check B vs C
                f_mean_b = float(
                    np.mean(
                        [
                            u_b[r.region_id]
                            for r in regions
                            if dec_map[r.region_id].action in (Action.BACKGROUND, Action.ARTIFACT)
                        ]
                    )
                )
                f_mean_c = float(
                    np.mean(
                        [
                            u_c[r.region_id]
                            for r in regions
                            if dec_map[r.region_id].action in (Action.BACKGROUND, Action.ARTIFACT)
                        ]
                    )
                )
                h_diff_bc = [
                    u_b[r.region_id] - u_c[r.region_id]
                    for r in regions
                    if dec_map[r.region_id].action in (Action.TARGET, Action.POINT_TARGET)
                ]
                gate3_b = (
                    (j_b >= j_c + 0.001)
                    and (f_mean_b <= f_mean_c - 0.002)
                    and (min(h_diff_bc, default=0.0) >= -0.015)
                )

                if not enable_validation_gate:
                    chosen_mode, chosen_w, chosen_st, chosen_cert = "B_UNGATED", w_trial_b, st_b, cert_b
                elif gate1_b and gate2_b and gate3_b:
                    chosen_mode, chosen_w, chosen_st, chosen_cert = "B_ENHANCED", w_trial_b, st_b, cert_b

            if chosen_mode is None:
                if not enable_validation_gate:
                    chosen_mode, chosen_w, chosen_st, chosen_cert = "C_UNGATED", w_trial_c, st_c, cert_c
                elif gate1_c and gate2_c:
                    chosen_mode, chosen_w, chosen_st, chosen_cert = "C_CONSERVATIVE", w_trial_c, st_c, cert_c

            iter_log["attempts"].append(
                {
                    "gamma": gamma,
                    "j_curr": round(j_curr, 4),
                    "j_c": round(j_c, 4),
                    "j_b": round(j_b, 4),
                    "gate1_c": gate1_c,
                    "gate2_c": gate2_c,
                    "gate1_b": gate1_b,
                    "gate2_b": gate2_b,
                    "gate3_b": gate3_b,
                    "chosen": chosen_mode,
                }
            )

            if chosen_mode is not None:
                w_curr = chosen_w
                state_curr = chosen_st
                n_accepted += 1
                if chosen_mode.startswith("B"):
                    enhanced_accepted += 1
                accepted_this_iter = True
                iter_log["status"] = f"ACCEPTED_{chosen_mode}"
                iter_log["drift"] = chosen_cert
                break

        if not accepted_this_iter:
            n_rollbacks += 1
            iter_log["status"] = "ROLLBACK_STOP"
            trace.append(iter_log)
            break

        trace.append(iter_log)

    final_cert = proposition2_whitened_drift_certificate(state_0, state_curr)
    cert_explore = certified_rank_projection(state_0.scores, state_curr.scores, mode="exploration")
    cert_strict = certified_rank_projection(state_0.scores, state_curr.scores, mode="strict")

    return PSRRunResult(
        initial_scores=state_0.scores,
        final_raw_scores=state_curr.scores,
        cert_explore=cert_explore,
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
