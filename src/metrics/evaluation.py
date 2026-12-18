"""Rigorous 3D-ROC, low-FPR, and closed-loop recovery evaluation suite for HAD."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def frozen_minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Fixed, GT-free linear min-max normalization into [0, 1].

    Prohibits any monotone nonlinear stretching (e.g. gamma/percentile clipping)
    that artificially inflates AUC_(D,tau), AUC_(F,tau), or SNPR.
    """
    arr = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros_like(arr, dtype=np.float64)
    s_min = float(np.min(arr[finite]))
    s_max = float(np.max(arr[finite]))
    if s_max - s_min <= 1e-15:
        return np.zeros_like(arr, dtype=np.float64)
    norm = (arr - s_min) / (s_max - s_min)
    norm = np.where(finite, norm, 0.0)
    return np.clip(norm, 0.0, 1.0)


def exact_step_threshold_auc(norm_scores: np.ndarray, mask: np.ndarray) -> float:
    """Exact integral int_0^1 P(s >= tau | mask) d tau for s in [0, 1].

    For right-continuous step survival function on [0, 1], this equals the exact
    class mean (verified by unit tests via both explicit step integration and mean).
    """
    vals = np.sort(norm_scores[mask])
    n = vals.size
    if n == 0:
        return float("nan")
    # Exact step integration over sorted breakpoints [0, v_0, v_1, ..., v_{n-1}, 1]
    edges = np.concatenate(([0.0], vals, [1.0]))
    widths = np.diff(edges)
    # On (v_{k-1}, v_k], fraction of samples >= tau is (n - k) / n
    heights = np.concatenate(([1.0], (n - np.arange(1, n + 1)) / float(n)))
    integral = float(np.sum(widths * heights))
    return integral


def compute_partial_auc(fpr: np.ndarray, tpr: np.ndarray, max_fpr: float) -> float:
    """Normalized partial ROC AUC on [0, max_fpr]: (1/max_fpr) * int_0^{max_fpr} TPR(u) du."""
    if max_fpr <= 0.0 or max_fpr > 1.0:
        raise ValueError(f"max_fpr must be in (0, 1], got {max_fpr}")
    if fpr[-1] < max_fpr:
        return float("nan")
    tpr_at_alpha = float(np.interp(max_fpr, fpr, tpr))
    keep = fpr < max_fpr
    xs = np.concatenate((fpr[keep], [max_fpr]))
    ys = np.concatenate((tpr[keep], [tpr_at_alpha]))
    area = float(np.trapz(ys, xs))
    return area / max_fpr


def compute_pd_at_pf(
    norm_scores: np.ndarray,
    gt_flat: np.ndarray,
    target_pf: float,
) -> Dict[str, float]:
    """Achievable detection rate P_D at strict false-alarm budget P_F <= target_pf.

    Avoids optimistic linear interpolation when N_- is too small for fine PF grids.
    """
    pos = gt_flat == 1
    neg = gt_flat == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return {"pd": float("nan"), "pf_actual": float("nan"), "pf_resolution": float("nan")}

    fpr, tpr, thresholds = roc_curve(gt_flat, norm_scores, drop_intermediate=False)
    valid = np.where(fpr <= target_pf + 1e-15)[0]
    if valid.size == 0:
        return {"pd": 0.0, "pf_actual": 0.0, "pf_resolution": 1.0 / n_neg}
    idx = int(valid[-1])
    return {
        "pd": float(tpr[idx]),
        "pf_actual": float(fpr[idx]),
        "pf_resolution": 1.0 / float(n_neg),
        "threshold": float(thresholds[idx]),
    }


def evaluate_detection_map(
    raw_scores: np.ndarray,
    gt: np.ndarray,
    initial_candidate_mask: Optional[np.ndarray] = None,
    initial_scores: Optional[np.ndarray] = None,
    recovery_pf_budget: float = 1e-2,
) -> Dict[str, float]:
    """Compute complete IEEE TGRS 3D-ROC + low-FPR + closed-loop recovery metrics."""
    s_norm = frozen_minmax_normalize(raw_scores).reshape(-1)
    y = (np.asarray(gt).reshape(-1) > 0).astype(np.uint8)

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Degenerate GT: n_pos={n_pos}, n_neg={n_neg}")

    # Constant map guard
    if float(np.max(s_norm) - np.min(s_norm)) <= 1e-15:
        auc_df = 0.5
        fpr = np.array([0.0, 1.0])
        tpr = np.array([0.0, 1.0])
    else:
        auc_df = float(roc_auc_score(y, s_norm))
        fpr, tpr, _ = roc_curve(y, s_norm, drop_intermediate=False)

    auc_d_tau = exact_step_threshold_auc(s_norm, y == 1)
    auc_f_tau = exact_step_threshold_auc(s_norm, y == 0)

    # Cross-check integral identity: exact step AUC == class mean
    mean_pos = float(np.mean(s_norm[y == 1]))
    mean_neg = float(np.mean(s_norm[y == 0]))
    assert abs(auc_d_tau - mean_pos) < 1e-10, f"AUC_D_tau mismatch: {auc_d_tau} vs {mean_pos}"
    assert abs(auc_f_tau - mean_neg) < 1e-10, f"AUC_F_tau mismatch: {auc_f_tau} vs {mean_neg}"

    auc_td = auc_df + auc_d_tau
    auc_bs = auc_df - auc_f_tau
    auc_tdbs = auc_d_tau - auc_f_tau
    auc_odp = auc_df + auc_d_tau - auc_f_tau
    auc_snpr = float(auc_d_tau / auc_f_tau) if auc_f_tau > 1e-15 else float("inf")

    pd_1e2 = compute_pd_at_pf(s_norm, y, 1e-2)
    pd_1e3 = compute_pd_at_pf(s_norm, y, 1e-3)
    pauc_001 = compute_partial_auc(fpr, tpr, 0.01)
    pauc_005 = compute_partial_auc(fpr, tpr, 0.05)
    aupr = float(average_precision_score(y, s_norm))

    metrics: Dict[str, float] = {
        "AUC_DF": auc_df,
        "AUC_D_tau": auc_d_tau,
        "AUC_F_tau": auc_f_tau,
        "AUC_TD": auc_td,
        "AUC_BS": auc_bs,
        "AUC_TDBS": auc_tdbs,
        "AUC_ODP": auc_odp,
        "AUC_SNPR": auc_snpr,
        "AUPR": aupr,
        "pAUC_0.01": pauc_001,
        "pAUC_0.05": pauc_005,
        "PD_at_PF_1e-2": pd_1e2["pd"],
        "PF_actual_1e-2": pd_1e2["pf_actual"],
        "PD_at_PF_1e-3": pd_1e3["pd"],
        "PF_actual_1e-3": pd_1e3["pf_actual"],
        "PF_resolution": 1.0 / float(n_neg),
    }

    # Closed-loop specific diagnostic: Initial-miss Recovery Rate (R_new)
    if initial_candidate_mask is not None:
        c0 = np.asarray(initial_candidate_mask).reshape(-1).astype(bool)
        missed_pos = (y == 1) & (~c0)
        n_missed = int(np.sum(missed_pos))
        pd_budget = compute_pd_at_pf(s_norm, y, recovery_pf_budget)
        tau_alpha = pd_budget.get("threshold", float("inf"))
        detected = s_norm >= tau_alpha
        if n_missed > 0:
            metrics["R_new"] = float(np.sum(missed_pos & detected) / n_missed)
        else:
            metrics["R_new"] = float("nan")

        if initial_scores is not None:
            s0_norm = frozen_minmax_normalize(initial_scores).reshape(-1)
            pd0_budget = compute_pd_at_pf(s0_norm, y, recovery_pf_budget)
            tau0 = pd0_budget.get("threshold", float("inf"))
            det0 = s0_norm >= tau0
            init_tp = (y == 1) & det0
            n_init_tp = int(np.sum(init_tp))
            metrics["initial_tp_loss_rate"] = (
                float(np.sum(init_tp & (~detected)) / n_init_tp)
                if n_init_tp > 0
                else float("nan")
            )
            init_tn = (y == 0) & (~det0)
            n_init_tn = int(np.sum(init_tn))
            metrics["new_fa_rate"] = (
                float(np.sum(init_tn & detected) / n_init_tn)
                if n_init_tn > 0
                else float("nan")
            )

    return metrics
