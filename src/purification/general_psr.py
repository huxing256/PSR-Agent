"""Detector-agnostic native closed-loop PSR purification for CRD, Auto-AD, and RGAE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.agent.backends import Action, DecisionBackend
from src.datasets.loader import SceneData
from src.detectors.crd import fit_weighted_crd
from src.detectors.deep_had import fit_autoad, fit_rgae
from src.detectors.grx import compute_kish_neff, fit_weighted_grx
from src.physics.descriptors import (
    build_scene_evidence_context,
    extract_region_descriptors,
)
from src.physics.proposal import compute_tail_probability, propose_regions
from src.purification.psr_loop import (
    PSRConfig,
    _global_evidence_utility,
    apply_damped_budgeted_update,
    build_target_weights,
)
from src.purification.rank_projection import RankProjectionResult, certified_rank_projection


@dataclass
class GenericPSRResult:
    detector_name: str
    initial_scores: np.ndarray
    final_raw_scores: np.ndarray
    cert_explore: RankProjectionResult
    cert_strict: RankProjectionResult
    final_weights: np.ndarray
    initial_candidate_mask: np.ndarray
    n_accepted: int
    n_rollbacks: int
    enhanced_accepted_count: int
    trace: List[Dict[str, Any]] = field(default_factory=list)


def run_psr_generic(
    scene: SceneData,
    detector_name: str,
    detector_fn: Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray],
    backend: DecisionBackend,
    cfg: Optional[PSRConfig] = None,
    aux_grx_scores: Optional[np.ndarray] = None,
    aux_crd_scores: Optional[np.ndarray] = None,
) -> GenericPSRResult:
    """Native detector-agnostic PSR closed loop: proposes candidates from the detector's OWN score map,
    validates via Gate 2 (evidence utility) + Gate 3 (paired counterfactual enhancement) + Gate 4 (Prop 3).
    """
    cfg = cfg or PSRConfig(max_outer_iters=2, w_min=0.15, w_max=1.8, budget_m_minus=0.025, budget_m_plus=0.015)
    h, w_dim, _ = scene.cube.shape
    valid = scene.valid_pixel_mask
    n_valid = int(np.sum(valid))

    ctx = build_scene_evidence_context(scene)
    grx0 = (
        aux_grx_scores
        if aux_grx_scores is not None
        else fit_weighted_grx(scene.cube, valid_mask=valid, rho=0.01).scores
    )
    crd0 = aux_crd_scores

    w_curr = np.ones((h, w_dim), dtype=np.float64)
    s0 = detector_fn(w_curr, None)
    s_curr = s0

    init_regions = propose_regions(s0, valid, reference_score=s0, auxiliary_score=crd0 if detector_name != "CRD" else grx0)
    init_cand_mask = np.zeros((h, w_dim), dtype=bool)
    for r in init_regions:
        init_cand_mask |= r.support_mask

    n_accepted = 0
    n_rollbacks = 0
    enhanced_accepted = 0
    trace: List[Dict[str, Any]] = []

    for it in range(cfg.max_outer_iters):
        regions = (
            init_regions
            if it == 0
            else propose_regions(
                s_curr,
                valid,
                reference_score=s0,
                auxiliary_score=crd0 if detector_name != "CRD" else grx0,
            )
        )
        if not regions:
            break

        descs = extract_region_descriptors(
            scene,
            ctx,
            regions,
            primary_score=s_curr,
            grx0_score=grx0,
            crd0_score=crd0,
        )
        decs, _ = backend.decide_batch(descs, iteration=it, stage="INITIAL")
        dec_map = {d.region_id: d for d in decs}

        has_action = any(
            d.action in (Action.TARGET, Action.POINT_TARGET, Action.BACKGROUND)
            for d in dec_map.values()
        )
        if not has_action:
            trace.append({"iter": it, "status": "NO_ACTION"})
            break

        w_hat_c = build_target_weights((h, w_dim), regions, dec_map, cfg.w_min, w_max=1.0)
        w_hat_b = build_target_weights((h, w_dim), regions, dec_map, cfg.w_min, w_max=cfg.w_max)

        q_curr = compute_tail_probability(s_curr, valid)
        j_curr, u_curr = _global_evidence_utility(regions, dec_map, q_curr)

        accepted_iter = False
        for gamma in cfg.gammas[:2]:
            w_c = apply_damped_budgeted_update(w_curr, w_hat_c, gamma, cfg, w_max_override=1.0)
            if compute_kish_neff(w_c) < cfg.min_neff_ratio * n_valid:
                continue
            s_c = detector_fn(w_c, None)
            q_c = compute_tail_probability(s_c, valid)
            j_c, u_c = _global_evidence_utility(regions, dec_map, q_c)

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
            gate_c = (
                (j_c - j_curr >= cfg.min_utility_gain)
                and (min(h_drops_c, default=0.0) >= -cfg.max_target_utility_drop)
                and (max(f_rises_c, default=0.0) <= cfg.max_fa_utility_rise)
            )

            chosen = None
            has_bg = cfg.enable_paired_enhancement and (cfg.w_max > 1.0) and np.any(w_hat_b > 1.0)
            if has_bg:
                w_b = apply_damped_budgeted_update(w_curr, w_hat_b, gamma, cfg, w_max_override=cfg.w_max)
                if compute_kish_neff(w_b) >= cfg.min_neff_ratio * n_valid:
                    vbg = w_b > 1.01
                    s_b = detector_fn(w_b, vbg)
                    q_b = compute_tail_probability(s_b, valid)
                    j_b, u_b = _global_evidence_utility(regions, dec_map, q_b)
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
                    gate_b = (
                        (j_b - j_curr >= cfg.min_utility_gain)
                        and (min(h_drops_b, default=0.0) >= -cfg.max_target_utility_drop)
                        and (max(f_rises_b, default=0.0) <= cfg.max_fa_utility_rise)
                    )
                    if gate_b and (j_b >= j_c + 0.001):
                        chosen = ("B_ENHANCED", w_b, s_b)

            if chosen is None and gate_c:
                chosen = ("C_CONSERVATIVE", w_c, s_c)

            if chosen is not None:
                mode_tag, w_curr, s_curr = chosen
                n_accepted += 1
                if mode_tag.startswith("B"):
                    enhanced_accepted += 1
                accepted_iter = True
                trace.append({"iter": it, "gamma": gamma, "status": f"ACCEPTED_{mode_tag}"})
                break

        if not accepted_iter:
            n_rollbacks += 1
            trace.append({"iter": it, "status": "ROLLBACK_STOP"})
            break

    return GenericPSRResult(
        detector_name=detector_name,
        initial_scores=s0,
        final_raw_scores=s_curr,
        cert_explore=certified_rank_projection(s0, s_curr, mode="exploration"),
        cert_strict=certified_rank_projection(s0, s_curr, mode="strict"),
        final_weights=w_curr,
        initial_candidate_mask=init_cand_mask,
        n_accepted=n_accepted,
        n_rollbacks=n_rollbacks,
        enhanced_accepted_count=enhanced_accepted,
        trace=trace,
    )


def run_psr_crd(
    scene: SceneData,
    backend: DecisionBackend,
    cfg: Optional[PSRConfig] = None,
    device: str = "cuda:0",
) -> GenericPSRResult:
    def _det(w: np.ndarray, _vbg: Optional[np.ndarray]) -> np.ndarray:
        return fit_weighted_crd(
            scene.cube,
            weights=w,
            valid_mask=scene.valid_pixel_mask,
            win_out=11,
            win_in=5,
            reg_lambda=1e-2,
            device=device,
        ).scores

    crd0 = _det(np.ones(scene.cube.shape[:2], dtype=np.float64), None)
    return run_psr_generic(scene, "CRD", _det, backend, cfg=cfg, aux_crd_scores=crd0)


def run_psr_autoad(
    scene: SceneData,
    backend: DecisionBackend,
    seed: int = 2026,
    cfg: Optional[PSRConfig] = None,
    device: str = "cuda:0",
    aux_crd_scores: Optional[np.ndarray] = None,
) -> GenericPSRResult:
    def _det(w: np.ndarray, vbg: Optional[np.ndarray]) -> np.ndarray:
        return fit_autoad(
            scene.cube,
            background_weight=w,
            verified_bg_mask=vbg,
            override_internal_bg=True,
            epochs=300,
            seed=seed,
            device=device,
        )

    return run_psr_generic(scene, "AutoAD", _det, backend, cfg=cfg, aux_crd_scores=aux_crd_scores)


def run_psr_rgae(
    scene: SceneData,
    backend: DecisionBackend,
    seed: int = 2026,
    cfg: Optional[PSRConfig] = None,
    device: str = "cuda:1",
    aux_crd_scores: Optional[np.ndarray] = None,
) -> GenericPSRResult:
    def _det(w: np.ndarray, _vbg: Optional[np.ndarray]) -> np.ndarray:
        return fit_rgae(
            scene.cube,
            background_weight=w,
            epochs=200,
            seed=seed,
            device=device,
        )

    return run_psr_generic(scene, "RGAE", _det, backend, cfg=cfg, aux_crd_scores=aux_crd_scores)
