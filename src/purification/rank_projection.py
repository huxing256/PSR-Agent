"""Proposition 3: GT-Free Low-FPR pAUC Degradation Bound & Certified Rank Projection."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class RankProjectionResult:
    projected_scores: np.ndarray  # (H, W) score map preserving baseline scale with certified order
    max_rank_drop: int
    k_prefix: int
    d_budget: int
    mode: str
    abs_pauc_loss_bound_beta01: float
    rel_pauc_retention_guarantee: float


def compute_rank_drop(baseline_scores: np.ndarray, trial_scores: np.ndarray) -> int:
    """Compute exact maximum downward rank displacement d = max_i [r'_i - r_i]_+ (GT-free)."""
    b = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    t = np.asarray(trial_scores, dtype=np.float64).reshape(-1)
    if b.size != t.size:
        raise ValueError("Score maps must have identical size.")
    # Strict deterministic tie-break by index
    idx = np.arange(b.size)
    order_b = np.lexsort((idx, -b))
    order_t = np.lexsort((idx, -t))

    rank_b = np.empty(b.size, dtype=np.int64)
    rank_t = np.empty(b.size, dtype=np.int64)
    rank_b[order_b] = np.arange(1, b.size + 1)
    rank_t[order_t] = np.arange(1, b.size + 1)
    return int(np.max(np.maximum(rank_t - rank_b, 0)))


def certified_rank_projection(
    baseline_scores: np.ndarray,
    trial_scores: np.ndarray,
    mode: str = "exploration",
    beta: float = 0.01,
    min_bg_fraction: float = 0.90,
) -> RankProjectionResult:
    """O(K log K) Certified Rank Projection guaranteeing Proposition 3 pAUC lower bound.

    Modes:
      - 'exploration': K = floor(0.02 * N), d = max(1, floor(0.0003 * N)).
        Unconditional worst-case loss <= (K + d/beta) / N (~0.047 - 0.050).
      - 'strict': K = floor(0.006 * N), d = max(1, floor(0.10 * (beta * min_bg_fraction * N - K + 1))).
        Guarantees pAUC_0.01(S') >= 0.90 * pAUC_0.01(S_0) under M >= 0.9N, and preserves PD@1e-2.

    The projected scores reassign the sorted baseline score values to the certified rank order
    so score-scale distribution is strictly preserved (preventing artificial SNPR/AUC_F_tau drift).
    """
    shape = baseline_scores.shape
    b = np.asarray(baseline_scores, dtype=np.float64).reshape(-1)
    t = np.asarray(trial_scores, dtype=np.float64).reshape(-1)
    n = b.size

    if mode == "exploration":
        k_prefix = max(1, int(np.floor(0.02 * n)))
        d_budget = max(1, int(np.floor(0.0003 * n)))
        rel_guarantee = float("nan")
    elif mode == "strict":
        k_prefix = max(1, int(np.floor(0.006 * n)))
        slack = beta * min_bg_fraction * n - k_prefix + 1.0
        d_budget = max(1, int(np.floor(0.10 * max(slack, 1.0))))
        rel_guarantee = max(0.0, 1.0 - d_budget / max(slack, 1.0))
    else:
        raise ValueError(f"Unknown projection mode: {mode}")

    idx = np.arange(n)
    order_b = np.lexsort((idx, -b))  # descending baseline order (length N)
    prefix_pixels = order_b[:k_prefix]

    # Map pixel_id -> 1-based baseline rank in 1..K
    base_rank_in_prefix: Dict[int, int] = {
        int(pix): r for r, pix in enumerate(prefix_pixels, start=1)
    }

    # Max-heap by trial score (negated for heapq min-heap), tie-broken by baseline rank
    heap = [(-float(t[pix]), base_rank_in_prefix[int(pix)], int(pix)) for pix in prefix_pixels]
    heapq.heapify(heap)

    placed = set()
    earliest_ptr = 0
    new_prefix = np.empty(k_prefix, dtype=np.int64)

    for pos in range(1, k_prefix + 1):
        while earliest_ptr < k_prefix and int(prefix_pixels[earliest_ptr]) in placed:
            earliest_ptr += 1

        earliest_pix = int(prefix_pixels[earliest_ptr])
        earliest_rank = earliest_ptr + 1  # 1-based baseline rank

        if earliest_rank + d_budget <= pos:
            chosen = earliest_pix
        else:
            while heap and heap[0][2] in placed:
                heapq.heappop(heap)
            _, _, chosen = heapq.heappop(heap)

        new_prefix[pos - 1] = chosen
        placed.add(chosen)

    # Combine certified prefix with untouched tail
    new_order = order_b.copy()
    new_order[:k_prefix] = new_prefix

    # Verify exact rank-drop bound inside prefix
    max_drop = 0
    for new_pos, pix in enumerate(new_prefix, start=1):
        drop = new_pos - base_rank_in_prefix[int(pix)]
        if drop > max_drop:
            max_drop = drop
    assert max_drop <= d_budget, f"Projection violated d_budget: {max_drop} > {d_budget}"

    # Assign sorted baseline score values to the certified ordering (preserves score scale!)
    sorted_b_vals = b[order_b]
    proj = np.empty(n, dtype=np.float64)
    proj[new_order] = sorted_b_vals

    abs_loss_bound = float((k_prefix + d_budget / beta) / float(n))

    return RankProjectionResult(
        projected_scores=proj.reshape(shape),
        max_rank_drop=max_drop,
        k_prefix=k_prefix,
        d_budget=d_budget,
        mode=mode,
        abs_pauc_loss_bound_beta01=abs_loss_bound,
        rel_pauc_retention_guarantee=rel_guarantee,
    )
