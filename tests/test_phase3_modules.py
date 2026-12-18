"""Unit & mathematical property tests for Phase 3 (Proposition 3, Proposal, Descriptors, Gate)."""

from __future__ import annotations

import itertools

import numpy as np

from src.agent.backends import Action, PhysicsBackend, validate_agent_decisions, build_evidence_packet
from src.datasets.loader import SceneData, SpectralMetadata
from src.metrics.evaluation import compute_partial_auc
from src.physics.descriptors import build_scene_evidence_context, extract_region_descriptors
from src.physics.proposal import propose_regions
from src.purification.rank_projection import certified_rank_projection, compute_rank_drop
from sklearn.metrics import roc_curve


def _exact_pauc_from_scores(scores: np.ndarray, y: np.ndarray, beta: float) -> float:
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return compute_partial_auc(fpr, tpr, beta)


def test_proposition3_exhaustive_small_sample_bound() -> None:
    """Exhaustively verify Proposition 3 across ALL non-empty positive/negative labelings for N=8."""
    n = 8
    rng = np.random.default_rng(2026)
    s0 = np.linspace(1.0, 0.1, n)  # strict descending ranks 1..8
    beta = 0.5  # meaningful for small N=8

    for _ in range(15):
        trial = rng.random(n)
        # Apply greedy projection with small d via manual check on full prefix
        # Directly test compute_rank_drop bound: pAUC_beta(S') >= pAUC_beta(S_0) - d / (beta * M)
        d = compute_rank_drop(s0, trial)
        for bits in itertools.product([0, 1], repeat=n):
            y = np.asarray(bits, dtype=np.uint8)
            p = int(np.sum(y))
            m = n - p
            if p == 0 or m == 0:
                continue
            pauc0 = _exact_pauc_from_scores(s0, y, beta)
            pauc1 = _exact_pauc_from_scores(trial, y, beta)
            bound = pauc0 - d / (beta * m)
            assert pauc1 >= bound - 1e-12, f"Violated Prop 3: {pauc1} < {bound} (d={d}, M={m})"


def test_certified_rank_projection_strict_retention_guarantee() -> None:
    """Verify strict Certified Rank Projection guarantees >=90% pAUC_0.01 retention on 100x100."""
    rng = np.random.default_rng(7)
    n = 10000
    s0 = rng.exponential(scale=1.0, size=(100, 100))
    # Adversarial trial score that tries to invert the top 200 pixels
    s_adv = -s0 + rng.normal(0, 0.01, size=(100, 100))

    res_strict = certified_rank_projection(s0, s_adv, mode="strict", beta=0.01)
    assert res_strict.max_rank_drop <= res_strict.d_budget

    # Construct a realistic GT (50 anomalies, M=9950 >= 0.9*N) with some in top 60
    gt = np.zeros(n, dtype=np.uint8)
    top_idx = np.argsort(-s0.ravel())
    gt[top_idx[:25]] = 1
    gt[top_idx[100:125]] = 1

    pauc0 = _exact_pauc_from_scores(s0.ravel(), gt, 0.01)
    pauc_strict = _exact_pauc_from_scores(res_strict.projected_scores.ravel(), gt, 0.01)
    assert pauc_strict >= 0.90 * pauc0 - 1e-9, f"Strict retention failed: {pauc_strict} vs 0.9*{pauc0}"


def test_negative_value_descriptor_and_continuum_unavailable() -> None:
    """Verify negative-valued HSI cubes compute material residual cleanly and flag continuum unavailable."""
    rng = np.random.default_rng(11)
    cube = rng.normal(loc=100.0, scale=10.0, size=(40, 40, 20))
    cube[0, 0, 0] = -35.0  # negative value like ABU-beach
    # Inject material anomaly at (20, 20) 3x3 with different spectral shape
    anom = np.linspace(100.0, 260.0, 20)
    anom[5:10] -= 80.0
    cube[19:22, 19:22, :] = anom

    scene = SceneData(
        scene_id="synthetic-neg",
        cube=cube,
        valid_pixel_mask=np.ones((40, 40), dtype=bool),
        valid_band_indices=np.arange(20),
        metadata=SpectralMetadata(wavelength_nm_available=False),
        sha256="0" * 64,
    )
    score = np.linalg.norm(cube - np.median(cube, axis=(0, 1)), axis=2)
    regions = propose_regions(score, scene.valid_pixel_mask, max_regions=6)
    assert len(regions) >= 1

    ctx = build_scene_evidence_context(scene)
    assert ctx.has_negative is True
    assert ctx.continuum_allowed is False
    descs = extract_region_descriptors(scene, ctx, regions, score, score, score)
    assert descs[0]["metadata"]["continuum_available"] is False
    assert np.isfinite(descs[0]["spectral"]["median_e_mat"])
    assert 0.0 <= descs[0]["spectral"]["median_eta"] <= 1.0

    # Validator must reject hallucinated citation of unavailable E13 (CONTINUUM_DEPTH)
    pkt, sha = build_evidence_packet(descs, iteration=0, stage="INITIAL")
    bad_resp = {
        "packet_sha256": sha,
        "stage": "INITIAL",
        "decisions": [
            {
                "region_id": descs[0]["region_id"],
                "action": "TARGET",
                "reason_codes": ["MATERIAL_DIFFERENCE"],
                "evidence_refs": [f"{descs[0]['region_id']}.E13"],  # unavailable!
                "queries": [],
            }
        ],
    }
    decs, errs = validate_agent_decisions(bad_resp, pkt, sha, stage="INITIAL")
    assert decs[0].action == Action.ABSTAIN
    assert any("unavailable" in e for e in errs)
