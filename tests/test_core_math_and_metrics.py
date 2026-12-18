"""Rigorous mathematical and metric verification tests for PSR-Agent."""

from __future__ import annotations

import numpy as np
import pytest

from src.detectors.crd import fit_weighted_crd
from src.detectors.grx import (
    fit_weighted_grx,
    proposition1_shrinkage_self_feedback_derivative,
    proposition2_score_bounds,
    proposition2_whitened_drift_certificate,
)
from src.metrics.evaluation import (
    evaluate_detection_map,
    exact_step_threshold_auc,
    frozen_minmax_normalize,
)


@pytest.mark.parametrize("rho", [0.0, 0.01, 0.15])
def test_proposition1_and_1_prime_finite_difference(rho: float) -> None:
    """Verify Proposition 1 (rho=0) and Proposition 1' (shrinkage rho>0) against finite diff."""
    rng = np.random.default_rng(42)
    cube = rng.normal(size=(10, 10, 6))
    weights = rng.uniform(0.2, 1.0, size=(10, 10))

    base_state = fit_weighted_grx(cube, weights=weights, rho=rho, tau=1e-4)
    t_fixed = base_state.shrinkage_target

    eps = 1e-6
    for idx in [0, 17, 53, 99]:
        analytical = proposition1_shrinkage_self_feedback_derivative(
            cube, weights, base_state, pixel_index=idx
        )
        assert analytical <= 1e-12

        w_plus = weights.reshape(-1).copy()
        w_minus = weights.reshape(-1).copy()
        w_plus[idx] *= np.exp(eps)
        w_minus[idx] *= np.exp(-eps)

        s_plus = fit_weighted_grx(
            cube, weights=w_plus.reshape(10, 10), rho=rho, tau=1e-4, shrinkage_target=t_fixed
        ).scores.reshape(-1)[idx]
        s_minus = fit_weighted_grx(
            cube, weights=w_minus.reshape(10, 10), rho=rho, tau=1e-4, shrinkage_target=t_fixed
        ).scores.reshape(-1)[idx]

        numerical = (s_plus - s_minus) / (2.0 * eps)
        assert abs(analytical - numerical) < 1e-6, (
            f"rho={rho}, idx={idx}: analytical={analytical}, numerical={numerical}"
        )


def test_proposition2_whitened_drift_bounds_hold_everywhere() -> None:
    """Verify Proposition 2 lower/upper score bounds hold across all pixels under weight drift."""
    rng = np.random.default_rng(123)
    cube = rng.normal(size=(16, 16, 8))
    w0 = np.ones((16, 16), dtype=np.float64)
    state0 = fit_weighted_grx(cube, weights=w0, rho=0.05, tau=1e-4)

    for trial in range(5):
        wt = w0.copy()
        # Downweight a small subset of pixels (mimicking agent intervention)
        mask = rng.random((16, 16)) < 0.08
        wt[mask] = rng.uniform(0.1, 0.5, size=int(np.sum(mask)))
        statet = fit_weighted_grx(
            cube, weights=wt, rho=0.05, tau=1e-4, shrinkage_target=state0.shrinkage_target
        )
        cert = proposition2_whitened_drift_certificate(state0, statet)
        assert cert["certificate_valid"], f"Trial {trial} exceeded delta_t < 1: {cert}"
        lo, hi = proposition2_score_bounds(state0.scores, cert["h_t"], cert["delta_t"])
        assert np.all(statet.scores >= lo - 1e-9)
        assert np.all(statet.scores <= hi + 1e-9)


def test_3d_roc_step_integral_and_monotone_invariance_warning() -> None:
    """Verify exact step integral == class means and confirm SNPR sensitivity to squaring."""
    rng = np.random.default_rng(7)
    gt = np.zeros((20, 20), dtype=np.uint8)
    gt[2:4, 2:4] = 1
    scores = rng.uniform(0.0, 0.4, size=(20, 20))
    scores[gt == 1] = rng.uniform(0.7, 1.0, size=int(np.sum(gt)))

    m1 = evaluate_detection_map(scores, gt)
    m2 = evaluate_detection_map(scores**2, gt)

    # Ranking metric AUC_DF is strictly invariant to squaring positive scores
    assert abs(m1["AUC_DF"] - m2["AUC_DF"]) < 1e-12
    # Threshold-integrated SNPR changes dramatically under monotone squaring (Codex Round 1 finding)
    assert m2["AUC_SNPR"] > m1["AUC_SNPR"]

    norm = frozen_minmax_normalize(scores).reshape(-1)
    assert abs(exact_step_threshold_auc(norm, gt.reshape(-1) == 1) - m1["AUC_D_tau"]) < 1e-12


def test_crd_dictionary_atom_weighting_changes_residual() -> None:
    """Verify dictionary-atom weighting in CRD genuinely modifies reconstruction residual."""
    rng = np.random.default_rng(99)
    cube = rng.normal(loc=0.5, scale=0.05, size=(15, 15, 10))
    # Inject two identical anomalies inside the outer ring of each other (background contamination)
    anom_spec = np.ones(10) * 2.5
    cube[7, 7, :] = anom_spec
    cube[7, 10, :] = anom_spec  # sits inside win_out=9, win_in=3 ring of (7,7)

    w_uniform = np.ones((15, 15), dtype=np.float64)
    s_uniform = fit_weighted_crd(cube, weights=w_uniform, win_out=9, win_in=3, reg_lambda=1e-2).scores

    # Downweight contaminating anomaly atom at (7, 10)
    w_purified = w_uniform.copy()
    w_purified[7, 10] = 0.05
    s_purified = fit_weighted_crd(cube, weights=w_purified, win_out=9, win_in=3, reg_lambda=1e-2).scores

    # Removing the contaminating anomaly atom from the ring MUST raise anomaly residual at (7, 7)
    assert s_purified[7, 7] > s_uniform[7, 7] * 1.15
