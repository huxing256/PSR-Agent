"""Weighted Shrinkage GRX, Proposition 1'/2 mathematical certificates, and IRW-GRX baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh


@dataclass
class GRXState:
    """Fitted state of a weighted shrinkage GRX background model."""

    mu: np.ndarray  # (B,)
    cov_sample: np.ndarray  # (B, B) weighted sample covariance C
    cov_shrunk: np.ndarray  # (B, B) Sigma = (1 - rho) * C + rho * T
    shrinkage_target: np.ndarray  # (B, B) fixed diagonal target T
    rho: float
    scores: np.ndarray  # (H, W) raw Mahalanobis squared distance
    n_eff: float
    cond_number: float
    logdet_sigma: float


def compute_kish_neff(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w = np.maximum(w, 0.0)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s2 <= 1e-18:
        return 0.0
    return (s1 * s1) / s2


def fit_weighted_grx(
    cube: np.ndarray,
    weights: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    rho: float = 0.01,
    tau: float = 1e-6,
    shrinkage_target: Optional[np.ndarray] = None,
) -> GRXState:
    """Fit weighted shrinkage GRX in FP64 with Cholesky solve.

    Sigma = (1 - rho) * C + rho * T,  where T = diag(max(diag(C_0), tau)) by default.
    Guarantees lambda_min(Sigma) >= rho * tau > 0.
    """
    h, w_dim, b = cube.shape
    x = np.asarray(cube, dtype=np.float64).reshape(-1, b)
    n = x.shape[0]

    m = (
        np.ones(n, dtype=np.float64)
        if valid_mask is None
        else np.asarray(valid_mask, dtype=np.float64).reshape(-1)
    )
    w = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )
    v = m * w
    v_sum = float(np.sum(v))
    if v_sum <= 1e-15:
        raise ValueError("Total effective background weight is zero.")

    p = v / v_sum
    mu = p @ x  # (B,)
    diff = x - mu  # (N, B)
    # Weighted covariance C = sum_i p_i (x_i - mu)(x_i - mu)^T
    cov_sample = (diff * p[:, None]).T @ diff
    cov_sample = 0.5 * (cov_sample + cov_sample.T)

    if shrinkage_target is None:
        diag_c = np.maximum(np.diag(cov_sample), tau)
        t_mat = np.diag(diag_c)
    else:
        t_mat = np.asarray(shrinkage_target, dtype=np.float64)

    sigma = (1.0 - rho) * cov_sample + rho * t_mat
    sigma = 0.5 * (sigma + sigma.T)

    c_fac, lower = cho_factor(sigma, lower=True, check_finite=False)
    # Solve Sigma^{-1} diff^T
    sol = cho_solve((c_fac, lower), diff.T, check_finite=False)  # (B, N)
    scores_flat = np.einsum("ij,ji->i", diff, sol)
    scores_flat = np.maximum(scores_flat, 0.0)

    logdet_sigma = float(2.0 * np.sum(np.log(np.diag(c_fac))))
    eigvals = eigh(sigma, eigvals_only=True)
    lam_min = float(np.min(eigvals))
    lam_max = float(np.max(eigvals))
    cond_number = float(lam_max / max(lam_min, 1e-18))

    return GRXState(
        mu=mu,
        cov_sample=cov_sample,
        cov_shrunk=sigma,
        shrinkage_target=t_mat,
        rho=rho,
        scores=scores_flat.reshape(h, w_dim),
        n_eff=compute_kish_neff(v),
        cond_number=cond_number,
        logdet_sigma=logdet_sigma,
    )


def gaussian_nll_on_anchors(
    cube: np.ndarray,
    state: GRXState,
    anchor_mask: np.ndarray,
) -> float:
    """Volume-penalized Gaussian validation NLL on frozen anchor set A:
    (1/|A|) sum_{i in A} [ s_i + log det(Sigma) ], shifted to be comparable across iterations.
    """
    mask = np.asarray(anchor_mask, dtype=bool)
    if not np.any(mask):
        return 0.0
    s_anchor = state.scores[mask]
    return float(np.mean(s_anchor) + state.logdet_sigma)


def proposition1_shrinkage_self_feedback_derivative(
    cube: np.ndarray,
    weights: np.ndarray,
    state: GRXState,
    pixel_index: int,
) -> float:
    """Analytical self-feedback derivative ds_i / d(log w_i) under shrinkage covariance
    Sigma = (1 - rho) * C + rho * T (Proposition 1' generalization of Proposition 1):

        ds_i / d(log w_i) = -p_i * [ s_i + (1 - rho) * s_i^2 + rho * d_i^T Sigma^{-1} T Sigma^{-1} d_i ] <= 0.

    When rho = 0, reduces identically to Proposition 1: -p_i * (s_i + s_i^2).
    """
    b = cube.shape[2]
    x = np.asarray(cube, dtype=np.float64).reshape(-1, b)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    p_i = float(w[pixel_index] / np.sum(w))
    d_i = x[pixel_index] - state.mu

    c_fac, lower = cho_factor(state.cov_shrunk, lower=True, check_finite=False)
    z_i = cho_solve((c_fac, lower), d_i, check_finite=False)  # Sigma^{-1} d_i
    s_i = float(d_i @ z_i)
    quad_t = float(z_i @ (state.shrinkage_target @ z_i))
    return -p_i * (s_i + (1.0 - state.rho) * (s_i * s_i) + state.rho * quad_t)


def proposition2_whitened_drift_certificate(
    state_0: GRXState,
    state_t: GRXState,
) -> Dict[str, float]:
    """Compute whitened background drift certificate (h_t, delta_t) for Proposition 2.

    h_t     = || Sigma_0^{-1/2} (mu_t - mu_0) ||_2
    delta_t = || Sigma_0^{-1/2} Sigma_t Sigma_0^{-1/2} - I ||_2

    If delta_t < 1, every pixel score satisfies:
        [sqrt(s_0(x)) - h_t]_+^2 / (1 + delta_t) <= s_t(x) <= (sqrt(s_0(x)) + h_t)^2 / (1 - delta_t).
    """
    eigvals, eigvecs = eigh(state_0.cov_shrunk)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-18))) @ eigvecs.T

    d_mu = state_t.mu - state_0.mu
    h_t = float(np.linalg.norm(inv_sqrt @ d_mu, ord=2))

    m_t = inv_sqrt @ state_t.cov_shrunk @ inv_sqrt
    m_t = 0.5 * (m_t + m_t.T)
    m_eigs = eigh(m_t, eigvals_only=True)
    delta_t = float(np.max(np.abs(m_eigs - 1.0)))

    return {
        "h_t": h_t,
        "delta_t": delta_t,
        "certificate_valid": bool(delta_t < 1.0),
    }


def proposition2_score_bounds(
    s0: np.ndarray,
    h_t: float,
    delta_t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Proposition 2 lower and upper score bounds for all pixels."""
    if delta_t >= 1.0:
        raise ValueError(f"Drift certificate invalid: delta_t={delta_t:.4f} >= 1.0")
    root_s0 = np.sqrt(np.maximum(np.asarray(s0, dtype=np.float64), 0.0))
    lower = np.maximum(root_s0 - h_t, 0.0) ** 2 / (1.0 + delta_t)
    upper = (root_s0 + h_t) ** 2 / (1.0 - delta_t)
    return lower, upper


def run_irw_grx_baseline(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    n_iters: int = 3,
    rho: float = 0.01,
    tau: float = 1e-6,
    eps_w: float = 0.05,
    decay_quantile: float = 95.0,
) -> Tuple[GRXState, np.ndarray]:
    """Classical Iteratively Reweighted GRX (Baseline A for ablation against PSR-Agent)."""
    h, w_dim, _ = cube.shape
    weights = np.ones((h, w_dim), dtype=np.float64)
    state = fit_weighted_grx(cube, weights=weights, valid_mask=valid_mask, rho=rho, tau=tau)
    t_frozen = state.shrinkage_target

    for _ in range(n_iters):
        s = state.scores
        scale = float(np.percentile(s, decay_quantile)) + 1e-12
        # Standard smooth robust exponential decay above high-score tail
        excess = np.maximum(s - scale, 0.0) / scale
        weights = np.clip(np.exp(-excess), eps_w, 1.0)
        state = fit_weighted_grx(
            cube,
            weights=weights,
            valid_mask=valid_mask,
            rho=rho,
            tau=tau,
            shrinkage_target=t_frozen,
        )

    return state, weights
