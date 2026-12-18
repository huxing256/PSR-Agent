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


def test_theorem1_part_i_multistep_envelope_and_pairwise_drift() -> None:
    """Verify Theorem 1 Part (i): uniform multi-step whitened envelope & pairwise accepted drift."""
    rng = np.random.default_rng(2026)
    h_dim, w_dim, b_dim = 20, 20, 8
    cube = rng.normal(size=(h_dim, w_dim, b_dim))
    w0 = np.ones((h_dim, w_dim), dtype=np.float64)
    st0 = fit_weighted_grx(cube, weights=w0, rho=0.01, tau=1e-4)
    t_fixed = st0.shrinkage_target

    h_max, delta_max = 0.10, 0.25
    accepted_states = [st0]

    for step in range(1, 5):
        wt = np.ones((h_dim, w_dim), dtype=np.float64)
        wt[0, :3] = max(0.25, 1.0 - 0.18 * step)
        wt[1, :3] = min(1.50, 1.0 + 0.10 * step)
        st = fit_weighted_grx(cube, weights=wt, rho=0.01, tau=1e-4, shrinkage_target=t_fixed)
        cert = proposition2_whitened_drift_certificate(st0, st)
        if cert["h_t"] <= h_max and cert["delta_t"] <= delta_max:
            accepted_states.append(st)
            # Uniform envelope with fixed (h_max, delta_max)
            lo_u, hi_u = proposition2_score_bounds(st0.scores, h_max, delta_max)
            assert np.all(st.scores >= lo_u - 1e-9)
            assert np.all(st.scores <= hi_u + 1e-9)

    assert len(accepted_states) >= 3
    # Pairwise accepted-state bounds <= 2 h_max and 2 delta_max
    vals, vecs = np.linalg.eigh(st0.cov_shrunk)
    q_inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    for s_a in accepted_states:
        for s_b in accepted_states:
            dh = float(np.linalg.norm(q_inv_sqrt @ (s_a.mu - s_b.mu)))
            dd = float(np.linalg.norm(q_inv_sqrt @ (s_a.cov_shrunk - s_b.cov_shrunk) @ q_inv_sqrt, ord=2))
            assert dh <= 2.0 * h_max + 1e-9
            assert dd <= 2.0 * delta_max + 1e-9


def test_theorem1_part_ii_corrupted_mass_error_propagation() -> None:
    """Verify Theorem 1 Part (ii): exact corrupted-mass moment bounds under unequal region sizes."""
    rng = np.random.default_rng(2027)
    h_dim, w_dim, b_dim = 25, 25, 6
    n_pix = h_dim * w_dim
    rho = 0.01
    cube = rng.normal(size=(h_dim, w_dim, b_dim))
    w0 = np.ones((h_dim, w_dim), dtype=np.float64)
    st0 = fit_weighted_grx(cube, weights=w0, rho=rho, tau=0.0)
    t_fixed = st0.shrinkage_target

    vals, vecs = np.linalg.eigh(st0.cov_shrunk)
    q_inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
    x_flat = cube.reshape(n_pix, b_dim)
    y_white = (x_flat - st0.mu[None, :]) @ q_inv_sqrt.T
    y_norms = np.linalg.norm(y_white, axis=1)

    # Unequal corrupted regions (one 2px region, one 10px region -> total <= budget 0.023)
    corr_mask = np.zeros(n_pix, dtype=bool)
    corr_mask[:10] = True
    corr_mask[50:52] = True
    w_corr = np.ones(n_pix, dtype=np.float64)
    w_corr[:10] = 0.25
    w_corr[50:52] = 1.50

    e_vec = w_corr - 1.0
    m_corr = float(np.sum(np.abs(e_vec[corr_mask])) / n_pix)
    e_bar = float(np.mean(e_vec))
    z_norm = 1.0 + e_bar
    r_max = float(np.max(y_norms[corr_mask]))

    st_corr = fit_weighted_grx(
        cube, weights=w_corr.reshape(h_dim, w_dim), rho=rho, tau=0.0, shrinkage_target=t_fixed
    )
    cert = proposition2_whitened_drift_certificate(st0, st_corr)

    # Exact Theorem 1 Part (ii-a) bounds
    h_bound = m_corr * r_max / z_norm
    delta_bound_exact = (abs(e_bar) + (1.0 - rho) * m_corr * (r_max**2)) / z_norm + (1.0 - rho) * (
        (m_corr * r_max / z_norm) ** 2
    )
    delta_bound_mass = (m_corr * (1.0 + (1.0 - rho) * (r_max**2))) / (1.0 - m_corr) + (1.0 - rho) * (
        (m_corr * r_max / (1.0 - m_corr)) ** 2
    )
    assert cert["h_t"] <= h_bound + 1e-9
    assert cert["delta_t"] <= delta_bound_exact + 1e-9
    assert cert["delta_t"] <= delta_bound_mass + 1e-9


def test_online_policy_gkl_projection_and_dual_monotonicity() -> None:
    """Verify OnlineSafePolicy GKL box-simplex projection & exact dual risk monotonicity."""
    from src.agent.adaptive_policy import AdaptivePolicyConfig, OnlineSafePolicy, project_gkl_box_simplex

    u = np.array([0.05, 0.2, 1.0, 2.5, 4.0, 8.0, 0.8], dtype=np.float64)
    th = project_gkl_box_simplex(u, lo=0.25, hi=3.0, target_sum=7.0)
    assert abs(float(np.sum(th)) - 7.0) < 1e-7
    assert np.all(th >= 0.25 - 1e-9) and np.all(th <= 3.0 + 1e-9)

    pol = OnlineSafePolicy(AdaptivePolicyConfig())
    phi = np.array([0.8, 0.7, 0.9, 0.1, 0.0, 0.0, 0.0], dtype=np.float64)
    pi0 = np.array([0.90, 0.05, 0.05], dtype=np.float64)
    risk = np.array([0.012, 0.0, 0.008], dtype=np.float64)

    # Exact initialization parity: pi_{theta_0, lambda_0} == pi_0
    p_init = pol.action_probs(phi, pi0, risk)
    assert np.allclose(p_init, pi0, atol=1e-12)

    # Exact derivative d E[r] / d lambda == -Var(r) <= 0
    eps = 1e-6
    pol.lam = 1.5
    p_mid = pol.action_probs(phi, pi0, risk)
    e_mid = float(np.dot(p_mid, risk))
    var_mid = float(np.dot(p_mid, (risk - e_mid) ** 2))
    pol.lam = 1.5 + eps
    e_plus = float(np.dot(pol.action_probs(phi, pi0, risk), risk))
    pol.lam = 1.5 - eps
    e_minus = float(np.dot(pol.action_probs(phi, pi0, risk), risk))
    num_deriv = (e_plus - e_minus) / (2.0 * eps)
    assert abs(num_deriv - (-var_mid)) < 1e-6
    assert num_deriv <= 1e-12

    # Dual-controlled damping strictly decreases with lambda
    pol.lam = 0.0
    g0 = pol.damped_gamma(0.5)
    pol.update_dual(0.30)
    assert pol.lam > 0.0
    assert pol.damped_gamma(0.5) < g0


def test_deep_trust_region_exact_baseline_parity() -> None:
    """Verify Auto-AD, PDBSNet, GT-HAD trust-region path has exact w=None == w=ones parity (<1e-6)."""
    from src.detectors.deep_had import fit_autoad
    from src.detectors.sota_had import fit_gthad, fit_pdbsnet
    from src.purification.general_psr import build_trust_anchor_mask

    rng = np.random.default_rng(77)
    cube = rng.uniform(0.1, 0.9, size=(16, 16, 12)).astype(np.float32)
    ones = np.ones((16, 16), dtype=np.float64)
    valid = np.ones((16, 16), dtype=bool)

    s_a_none, rec_a = fit_autoad(cube, background_weight=None, epochs=8, seed=2026, device="cpu", return_recon=True)
    anc_ones = build_trust_anchor_mask(s_a_none, valid, ones)
    assert float(np.max(np.abs(anc_ones))) == 0.0
    s_a_ones = fit_autoad(
        cube, background_weight=ones, ref_recon=rec_a, trust_anchor_mask=anc_ones,
        trust_reg_mu=0.5, epochs=8, seed=2026, device="cpu"
    )
    assert float(np.max(np.abs(s_a_none - s_a_ones))) < 1e-6

    s_p_none, rec_p = fit_pdbsnet(cube, background_weight=None, epochs=8, seed=2026, device="cpu", return_recon=True)
    s_p_ones = fit_pdbsnet(
        cube, background_weight=ones, ref_recon=rec_p, trust_anchor_mask=anc_ones,
        trust_reg_mu=0.5, epochs=8, seed=2026, device="cpu"
    )
    assert float(np.max(np.abs(s_p_none - s_p_ones))) < 1e-6

    s_g_none, rec_g = fit_gthad(cube, background_weight=None, win_size=8, epochs=8, seed=2026, device="cpu", return_recon=True)
    s_g_ones = fit_gthad(
        cube, background_weight=ones, ref_recon=rec_g, trust_anchor_mask=anc_ones,
        trust_reg_mu=0.5, win_size=8, epochs=8, seed=2026, device="cpu"
    )
    assert float(np.max(np.abs(s_g_none - s_g_ones))) < 1e-6
