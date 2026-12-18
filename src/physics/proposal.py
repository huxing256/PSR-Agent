"""Multi-scale candidate region proposal in rank-tail space (GT-free)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label, maximum_filter
from scipy.stats import rankdata
from skimage.segmentation import watershed


@dataclass
class CandidateRegion:
    region_id: str
    peak_rc: Tuple[int, int]
    core_mask: np.ndarray  # bool (H, W)
    support_mask: np.ndarray  # bool (H, W)
    context_mask: np.ndarray  # bool (H, W)
    scales: Tuple[float, ...]
    source_channels: Tuple[str, ...]
    peak_tail_q: float
    area: int
    priority: float


def compute_tail_probability(score: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Descending mid-rank tail probability q_i in (0, 1]. Strictly monotone-invariant."""
    valid = np.asarray(valid_mask, dtype=bool)
    x = np.asarray(score, dtype=np.float64)[valid]
    n = x.size
    out = np.ones(score.shape, dtype=np.float64)
    if n == 0:
        return out
    q = (rankdata(-x, method="average") - 0.5) / float(n)
    out[valid] = np.clip(q, 0.5 / float(n), 1.0)
    return out


def tail_log_transform(q: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    valid = np.asarray(valid_mask, dtype=bool)
    n = max(int(np.sum(valid)), 1)
    out = np.zeros(q.shape, dtype=np.float64)
    out[valid] = -np.log10(np.maximum(q[valid], 0.5 / float(n)))
    return out


def masked_gaussian_smooth(field: np.ndarray, valid_mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return np.where(valid_mask, field, 0.0)
    m = valid_mask.astype(np.float64)
    num = gaussian_filter(np.where(valid_mask, field, 0.0), sigma=sigma, mode="nearest")
    den = gaussian_filter(m, sigma=sigma, mode="nearest")
    return np.where(valid_mask, num / np.maximum(den, 1e-12), 0.0)


def _extract_scale_components(
    l_map: np.ndarray,
    q_map: np.ndarray,
    raw_score: np.ndarray,
    valid_mask: np.ndarray,
    sigma: float,
    q_seed: float,
    q_grow: float,
    max_area: int,
    channel: str,
) -> List[Dict]:
    high = (q_map <= q_seed) & valid_mask
    low = (q_map <= q_grow) & valid_mask
    if not np.any(high):
        return []

    cc_map, n_cc = label(low, structure=np.ones((3, 3), dtype=np.uint8))
    results: List[Dict] = []

    # 3x3 local maxima for peak detection
    local_max = (l_map == maximum_filter(l_map, size=3, mode="nearest")) & high

    for cid in range(1, n_cc + 1):
        comp = cc_map == cid
        if not np.any(comp & high):
            continue
        area = int(np.sum(comp))
        if area > max_area:
            # Keep tighter seed core if grown blob exceeds max_area
            comp = comp & high
            area = int(np.sum(comp))
            if area == 0:
                continue

        # Find seed peaks inside this component
        peak_coords = np.argwhere(comp & local_max)
        if peak_coords.shape[0] == 0:
            # Fallback to maximum inside comp
            coords = np.argwhere(comp)
            vals = raw_score[coords[:, 0], coords[:, 1]]
            best = coords[int(np.argmax(vals))]
            peak_coords = best[None, :]

        # Deduplicate adjacent plateau peaks: keep highest raw_score, then (r, c)
        peak_list = sorted(
            [(int(r), int(c)) for r, c in peak_coords],
            key=lambda rc: (-float(raw_score[rc[0], rc[1]]), rc[0], rc[1]),
        )
        kept_peaks: List[Tuple[int, int]] = []
        min_sep = max(3.0, 2.0 * sigma)
        for rc in peak_list:
            if all(np.hypot(rc[0] - kr, rc[1] - kc) > min_sep for kr, kc in kept_peaks):
                kept_peaks.append(rc)

        # Split only if multiple distinct well-separated seed peaks exist
        sub_masks: List[Tuple[Tuple[int, int], np.ndarray]] = []
        if len(kept_peaks) >= 2:
            # Check persistence via simple path / watershed saddle check
            markers = np.zeros_like(cc_map, dtype=np.int32)
            for idx_p, (pr, pc) in enumerate(kept_peaks, start=1):
                markers[pr, pc] = idx_p
            ws = watershed(-l_map, markers=markers, mask=comp)
            # Verify persistence between peaks: compare weak peak vs boundary saddle
            valid_split = False
            for idx_p, (pr, pc) in enumerate(kept_peaks, start=1):
                sub = ws == idx_p
                if np.sum(sub) == 0:
                    continue
                border = binary_dilation(sub, structure=np.ones((3, 3))) & comp & (~sub)
                if np.any(border):
                    saddle = float(np.max(l_map[border]))
                    if float(l_map[pr, pc]) - saddle > 0.45:
                        valid_split = True
            if valid_split:
                for idx_p, (pr, pc) in enumerate(kept_peaks, start=1):
                    sub = ws == idx_p
                    if np.any(sub & high):
                        sub_masks.append(((pr, pc), sub))
            else:
                sub_masks.append((kept_peaks[0], comp))
        else:
            sub_masks.append((kept_peaks[0], comp))

        for pk, msk in sub_masks:
            results.append(
                {
                    "peak_rc": pk,
                    "mask": msk,
                    "sigma": sigma,
                    "channel": channel,
                }
            )
    return results


def propose_regions(
    score: np.ndarray,
    valid_mask: np.ndarray,
    reference_score: Optional[np.ndarray] = None,
    auxiliary_score: Optional[np.ndarray] = None,
    max_regions: Optional[int] = None,
) -> List[CandidateRegion]:
    """Multi-scale, rank-invariant candidate region proposal (8-16 regions, no GT)."""
    h, w = score.shape
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return []

    # Constant score map guard
    vals = score[valid_mask]
    if float(np.max(vals) - np.min(vals)) <= 1e-15:
        return []

    is_large = (h * w) >= 15000
    k_budget = max_regions if max_regions is not None else (16 if is_large else 12)
    max_area = 225 if is_large else 100

    q0 = compute_tail_probability(score, valid_mask)
    l0 = tail_log_transform(q0, valid_mask)

    q_ref = (
        compute_tail_probability(reference_score, valid_mask)
        if reference_score is not None
        else None
    )
    q_aux = (
        compute_tail_probability(auxiliary_score, valid_mask)
        if auxiliary_score is not None
        else None
    )

    scale_specs = [
        (0.0, 0.005, 0.020, "raw_extreme"),
        (0.8, 0.010, 0.035, "multiscale"),
        (1.6, 0.015, 0.050, "multiscale"),
        (3.2, 0.020, 0.080, "multiscale"),
    ]

    raw_cands: List[Dict] = []
    q_by_scale: Dict[float, np.ndarray] = {}

    for sigma, q_seed, q_grow, ch in scale_specs:
        l_s = masked_gaussian_smooth(l0, valid_mask, sigma)
        q_s = compute_tail_probability(l_s, valid_mask)
        q_by_scale[sigma] = q_s
        raw_cands.extend(
            _extract_scale_components(
                l_s, q_s, score, valid_mask, sigma, q_seed, q_grow, max_area, ch
            )
        )

    # Secondary-score exploration channel: 0.01 < q0 <= 0.10 supported by multiscale / aux / ref drop
    sec_mask = (q0 > 0.01) & (q0 <= 0.10) & valid_mask
    cond = (q_by_scale[1.6] <= 0.02) | (q_by_scale[3.2] <= 0.02)
    if q_aux is not None:
        cond = cond | (q_aux <= 0.01)
    if q_ref is not None:
        cond = cond | (q_ref <= 0.01)
    sec_seed = sec_mask & cond
    if np.any(sec_seed):
        cc_sec, n_sec = label(sec_seed, structure=np.ones((3, 3), dtype=np.uint8))
        for cid in range(1, n_sec + 1):
            comp = cc_sec == cid
            if int(np.sum(comp)) > max_area:
                continue
            coords = np.argwhere(comp)
            best = coords[int(np.argmin(q0[coords[:, 0], coords[:, 1]]))]
            raw_cands.append(
                {
                    "peak_rc": (int(best[0]), int(best[1])),
                    "mask": comp,
                    "sigma": 0.0,
                    "channel": "secondary_explore",
                }
            )

    # Auxiliary detector channel (e.g. frozen CRD top 0.5%)
    if q_aux is not None:
        l_aux = tail_log_transform(q_aux, valid_mask)
        raw_cands.extend(
            _extract_scale_components(
                l_aux, q_aux, auxiliary_score, valid_mask, 0.0, 0.005, 0.020, max_area, "auxiliary"
            )
        )

    if not raw_cands:
        return []

    # Cross-scale merging (IoU >= 0.35 or IoM >= 0.65 & d_peak <= 3)
    # Sort finest scale & highest peak first
    raw_cands.sort(
        key=lambda c: (
            c["sigma"],
            float(q0[c["peak_rc"][0], c["peak_rc"][1]]),
            c["peak_rc"],
        )
    )

    merged: List[Dict] = []
    for cand in raw_cands:
        cmask = cand["mask"]
        cpeak = cand["peak_rc"]
        c_area = int(np.sum(cmask))
        matched_idx: Optional[int] = None

        for idx_m, m in enumerate(merged):
            mmask = m["support_mask"]
            inter = int(np.sum(cmask & mmask))
            if inter == 0:
                continue
            union = int(np.sum(cmask | mmask))
            iou = inter / float(max(union, 1))
            iom = inter / float(max(min(c_area, int(np.sum(mmask))), 1))
            d_peak = float(np.hypot(cpeak[0] - m["peak_rc"][0], cpeak[1] - m["peak_rc"][1]))
            if iou >= 0.35 or (iom >= 0.65 and d_peak <= 3.0):
                matched_idx = idx_m
                break

        if matched_idx is not None:
            m = merged[matched_idx]
            if cand["sigma"] <= 1.6:
                m["support_mask"] = m["support_mask"] | cmask
            m["context_mask"] = m["context_mask"] | cmask
            m["scales"].add(cand["sigma"])
            m["channels"].add(cand["channel"])
            if float(q0[cpeak[0], cpeak[1]]) < float(q0[m["peak_rc"][0], m["peak_rc"][1]]):
                m["peak_rc"] = cpeak
        else:
            merged.append(
                {
                    "peak_rc": cpeak,
                    "support_mask": cmask.copy(),
                    "context_mask": cmask.copy(),
                    "scales": {cand["sigma"]},
                    "channels": {cand["channel"]},
                }
            )

    # Construct core_mask and priority J_R
    final_pool: List[CandidateRegion] = []
    for m in merged:
        supp = m["support_mask"]
        pr, pc = m["peak_rc"]
        q_vals = q0[supp]
        q_min = float(np.min(q_vals))

        # Core mask: q0 <= min(0.10, max(0.01, 2*q_min)) connected to peak
        if int(np.sum(supp)) == 1:
            core = supp.copy()
        else:
            q_thr = min(0.10, max(0.01, 2.0 * q_min))
            core_raw = supp & (q0 <= q_thr)
            core_raw[pr, pc] = True
            cc_c, _ = label(core_raw, structure=np.ones((3, 3), dtype=np.uint8))
            core = cc_c == cc_c[pr, pc]

        e_peak = min(1.0, -np.log10(max(q_min, 1e-6)) / 4.0)
        e_mass = float(np.mean(np.maximum(1.0 - q_vals / 0.05, 0.0)))
        e_persist = min(1.0, len(m["scales"]) / 4.0)

        if q_aux is not None:
            q_aux_min = float(np.min(q_aux[core]))
            e_aux = min(1.0, -np.log10(max(q_aux_min, 1e-6)) / 4.0)
            prio = 0.35 * e_peak + 0.25 * e_mass + 0.20 * e_persist + 0.20 * e_aux
        else:
            prio = (0.35 * e_peak + 0.25 * e_mass + 0.20 * e_persist) / 0.80

        final_pool.append(
            CandidateRegion(
                region_id="",
                peak_rc=(pr, pc),
                core_mask=core,
                support_mask=supp,
                context_mask=m["context_mask"],
                scales=tuple(sorted(m["scales"])),
                source_channels=tuple(sorted(m["channels"])),
                peak_tail_q=q_min,
                area=int(np.sum(core)),
                priority=float(prio),
            )
        )

    # Channel quota selection + priority backfill up to k_budget
    quotas = (
        {"raw_extreme": 5, "multiscale": 5, "secondary_explore": 4, "auxiliary": 2}
        if is_large
        else {"raw_extreme": 4, "multiscale": 4, "secondary_explore": 3, "auxiliary": 1}
    )

    selected: List[CandidateRegion] = []
    used_indices = set()

    for ch, cap in quotas.items():
        idxs = [
            i for i, r in enumerate(final_pool) if ch in r.source_channels and i not in used_indices
        ]
        idxs.sort(key=lambda i: (-final_pool[i].priority, final_pool[i].peak_rc))
        for i in idxs[:cap]:
            if len(selected) < k_budget:
                selected.append(final_pool[i])
                used_indices.add(i)

    # Backfill remaining budget by global priority
    if len(selected) < k_budget:
        rem = [i for i in range(len(final_pool)) if i not in used_indices]
        rem.sort(key=lambda i: (-final_pool[i].priority, final_pool[i].peak_rc))
        for i in rem[: k_budget - len(selected)]:
            selected.append(final_pool[i])

    # Sort deterministically by priority then assign anonymous IDs R001..R016
    selected.sort(key=lambda r: (-r.priority, r.peak_rc))
    for k, reg in enumerate(selected, start=1):
        reg.region_id = f"R{k:03d}"

    return selected
