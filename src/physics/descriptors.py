"""Metadata-Aware Spectral-Spatial Evidence Descriptor (handles negative values & missing nm)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import ConvexHull

from src.datasets.loader import SceneData
from src.physics.proposal import CandidateRegion, compute_tail_probability


@dataclass
class SceneEvidenceContext:
    """Precomputed scene-level robust statistics (strictly GT-free)."""

    x_native: np.ndarray  # (H, W, B)
    x_robust: np.ndarray  # (H, W, B)
    band_med: np.ndarray  # (B,)
    band_scale: np.ndarray  # (B,)
    eps_x: float
    brightness_map: np.ndarray  # (H, W) L2 norm or robust energy
    brightness_pct: np.ndarray  # (H, W) percentile in [0, 1]
    pc1_map: np.ndarray  # (H, W)
    has_negative: bool
    continuum_allowed: bool
    continuum_reason: Optional[str]


def build_scene_evidence_context(scene: SceneData) -> SceneEvidenceContext:
    """Compute three separated views & robust band statistics without altering physical zero."""
    x = np.asarray(scene.cube, dtype=np.float64)
    h, w, b = x.shape
    valid = scene.valid_pixel_mask
    x_valid = x[valid]

    med = np.nanmedian(x_valid, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(x_valid - med), axis=0)
    span = np.nanquantile(x_valid, 0.99, axis=0) - np.nanquantile(x_valid, 0.01, axis=0)
    pos_spans = span[span > 0]
    med_span = float(np.median(pos_spans)) if pos_spans.size > 0 else 1.0
    eps_x = 1e-8 * max(1.0, med_span)

    scale = np.maximum.reduce([mad, 0.01 * span, np.full_like(mad, eps_x)])
    x_robust = (x - med[None, None, :]) / scale[None, None, :]

    # Brightness proxy: median across bands (handles negative values gracefully) + L2 norm
    bright = np.median(x, axis=2)
    b_flat = bright[valid]
    # Percentile rank in [0, 1]
    order = np.argsort(b_flat)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, b_flat.size)
    bright_pct = np.zeros((h, w), dtype=np.float64)
    bright_pct[valid] = ranks

    # Fast PC1 via SVD of centered robust matrix (subsampled if large)
    xr_flat = np.clip(x_robust[valid], -10.0, 10.0)
    xr_centered = xr_flat - np.mean(xr_flat, axis=0, keepdims=True)
    # Power iteration for top singular vector (fast & deterministic)
    v = np.ones(b, dtype=np.float64) / np.sqrt(b)
    for _ in range(12):
        u = xr_centered @ v
        v_new = xr_centered.T @ u
        nrm = float(np.linalg.norm(v_new))
        if nrm <= 1e-12:
            break
        v = v_new / nrm
    pc1 = np.zeros((h, w), dtype=np.float64)
    pc1[valid] = xr_centered @ v

    has_negative = bool(np.min(x_valid) < 0.0)
    if not scene.metadata.wavelength_nm_available:
        cont_allowed = False
        cont_reason = "MISSING_WAVELENGTH_TABLE"
    elif has_negative:
        cont_allowed = False
        cont_reason = "NEGATIVE_VALUES_PRESENT"
    elif scene.metadata.radiometric_calibration not in ("reflectance", "radiance"):
        cont_allowed = False
        cont_reason = "UNKNOWN_RADIOMETRIC_CALIBRATION"
    else:
        cont_allowed = True
        cont_reason = None

    return SceneEvidenceContext(
        x_native=x,
        x_robust=x_robust,
        band_med=med,
        band_scale=scale,
        eps_x=eps_x,
        brightness_map=bright,
        brightness_pct=bright_pct,
        pc1_map=pc1,
        has_negative=has_negative,
        continuum_allowed=cont_allowed,
        continuum_reason=cont_reason,
    )


def _material_residual_decomp(
    c_spec: np.ndarray,
    a_spec: np.ndarray,
    d_scale: np.ndarray,
) -> Dict[str, float]:
    """Weighted affine fit c ~ g * a + b * 1 (g >= 0) separating gain/offset from material shape."""
    inv_v = 1.0 / np.maximum(d_scale * d_scale, 1e-18)
    w_sum = float(np.sum(inv_v))
    a_bar = float(np.sum(inv_v * a_spec) / w_sum)
    c_bar = float(np.sum(inv_v * c_spec) / w_sum)

    da = a_spec - a_bar
    dc = c_spec - c_bar
    denom = float(np.sum(inv_v * da * da))
    if denom <= 1e-18:
        g_star = 0.0
    else:
        g_star = max(0.0, float(np.sum(inv_v * da * dc) / denom))
    b_star = c_bar - g_star * a_bar

    resid = (c_spec - g_star * a_spec - b_star) / d_scale
    raw_diff = (c_spec - a_spec) / d_scale

    e_mat = float(np.sqrt(np.mean(np.minimum(resid * resid, 64.0))))
    num_e = float(np.sum(resid * resid))
    den_e = float(np.sum(raw_diff * raw_diff)) + 1e-12
    eta = float(np.clip(num_e / den_e, 0.0, 1.0))

    return {"g": g_star, "b": b_star, "e_mat": e_mat, "eta": eta}


def _compute_sam_and_brightness_ratio(
    c_spec: np.ndarray, a_spec: np.ndarray
) -> Tuple[Optional[float], Optional[float]]:
    nc = float(np.linalg.norm(c_spec))
    na = float(np.linalg.norm(a_spec))
    if nc <= 1e-10 or na <= 1e-10:
        return None, None
    cos_val = float(np.clip(np.dot(c_spec, a_spec) / (nc * na), -1.0, 1.0))
    sam = float(np.arccos(cos_val))
    l_ratio = float(np.log((nc + 1e-12) / (na + 1e-12)))
    return sam, l_ratio


def _spectral_roughness_and_impulse(diff_z: np.ndarray) -> Dict[str, float]:
    """1st/2nd spectral difference roughness + narrow-band impulse concentration."""
    abs_d = np.abs(diff_z)
    sq_d = diff_z * diff_z
    total_e = float(np.sum(sq_d)) + 1e-12

    # Top-3 band energy concentration (catches narrow-band spikes/bad bands)
    top3 = float(np.sum(np.sort(sq_d)[-3:])) / total_e
    # Effective number of bands (inverse participation ratio)
    p = sq_d / total_e
    eff_bands = float(1.0 / max(float(np.sum(p * p)), 1e-12))

    # 2nd order difference roughness along band index
    if diff_z.size >= 3:
        d2 = diff_z[2:] - 2.0 * diff_z[1:-1] + diff_z[:-2]
        rough_d2 = float(np.median(np.abs(d2)) / (float(np.median(abs_d)) + 1e-6))
    else:
        rough_d2 = 0.0

    # 8-block spectral support: how many of 8 contiguous band blocks have strong residual (>2.5)
    blocks = np.array_split(abs_d, 8)
    block_support = int(sum(1 for blk in blocks if float(np.mean(blk)) >= 2.0))

    return {
        "concentration_3band": top3,
        "effective_bands": eff_bands,
        "roughness_d2": rough_d2,
        "spectral_block_support": block_support,
    }


def _compute_2d_fft_stripe_evidence(
    pc1: np.ndarray,
    region_mask: np.ndarray,
    peak_rc: Tuple[int, int],
) -> Dict[str, float]:
    """Local 2D FFT axial stripe energy + row/col line-bias z-score."""
    h, w = pc1.shape
    pr, pc = peak_rc
    win = 16
    r0, r1 = max(0, pr - win), min(h, pr + win)
    c0, c1 = max(0, pc - win), min(w, pc + win)
    patch = pc1[r0:r1, c0:c1]

    if patch.shape[0] < 8 or patch.shape[1] < 8:
        return {
            "stripe_energy_ratio": 0.0,
            "line_bias_z": 0.0,
            "line_coverage": 0.0,
        }

    # High-pass detrend + Hann window
    detrend = patch - gaussian_filter(patch, sigma=2.0, mode="nearest")
    wy = np.hanning(patch.shape[0])[:, None]
    wx = np.hanning(patch.shape[1])[None, :]
    fft2 = np.fft.fftshift(np.fft.fft2(detrend * wy * wx))
    power = np.abs(fft2) ** 2

    cy, cx = patch.shape[0] // 2, patch.shape[1] // 2
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    dist_dc = np.hypot(yy - cy, xx - cx)
    valid_freq = dist_dc >= 2.0
    total_p = float(np.sum(power[valid_freq])) + 1e-12

    # Horizontal stripes -> vertical freq axis (|x - cx| <= 1); vertical stripes -> horizontal freq axis
    axis_x = valid_freq & (np.abs(yy - cy) <= 1)
    axis_y = valid_freq & (np.abs(xx - cx) <= 1)
    e_x = float(np.sum(power[axis_x]) / total_p)
    e_y = float(np.sum(power[axis_y]) / total_p)
    stripe_ratio = max(e_x, e_y)

    # Check if anomaly extends along entire row/column across full image (true striping artifact)
    row_med = np.median(pc1, axis=1)
    col_med = np.median(pc1, axis=0)
    row_z = abs(row_med[pr] - np.median(row_med)) / (1.4826 * np.median(np.abs(row_med - np.median(row_med))) + 1e-6)
    col_z = abs(col_med[pc] - np.median(col_med)) / (1.4826 * np.median(np.abs(col_med - np.median(col_med))) + 1e-6)
    line_bias_z = float(max(row_z, col_z))

    # Coverage of high residuals along the dominant row or column
    if row_z >= col_z:
        line_vals = np.abs(pc1[pr, :] - np.median(pc1))
    else:
        line_vals = np.abs(pc1[:, pc] - np.median(pc1))
    thr = 2.0 * (1.4826 * np.median(np.abs(pc1 - np.median(pc1))) + 1e-6)
    line_cov = float(np.mean(line_vals > thr))

    return {
        "stripe_energy_ratio": stripe_ratio,
        "line_bias_z": line_bias_z,
        "line_coverage": line_cov,
    }


def _compute_spatial_and_edge_evidence(
    ctx: SceneEvidenceContext,
    region: CandidateRegion,
    score: np.ndarray,
    ring_masks: List[np.ndarray],
) -> Dict[str, Any]:
    """Morphology, internal spectral coherence, 8-sector edge explanation, and non-local repetition."""
    h, w, b = ctx.x_native.shape
    core = region.core_mask
    supp = region.support_mask
    coords = np.argwhere(supp)
    area_core = int(np.sum(core))
    area_supp = int(np.sum(supp))

    # Elongation via PCA of coordinates
    if area_supp >= 3:
        pts = coords.astype(np.float64) - np.mean(coords, axis=0)
        cov_xy = (pts.T @ pts) / float(area_supp)
        eigs = np.sort(np.linalg.eigvalsh(cov_xy))[::-1]
        elong = float(np.sqrt(max(eigs[0], 0.0) / (max(eigs[1], 0.0) + 0.25)))
    else:
        elong = 1.0

    # Solidity
    if area_supp >= 4:
        try:
            hull_area = float(ConvexHull(coords).volume)  # in 2D, .volume is area
            solidity = float(min(1.0, area_supp / max(hull_area, 1.0)))
        except Exception:
            solidity = 1.0
    else:
        solidity = 1.0

    # Internal spatial-spectral cosine coherence inside core
    c_pix = ctx.x_robust[core]  # (K, B)
    c_med = np.median(c_pix, axis=0)
    c_nrm = float(np.linalg.norm(c_med)) + 1e-12
    if area_core >= 2:
        p_nrms = np.linalg.norm(c_pix, axis=1) + 1e-12
        cos_vals = (c_pix @ c_med) / (p_nrms * c_nrm)
        spatial_cosine = float(np.median(cos_vals))
    else:
        spatial_cosine = 1.0

    # 8-sector background explanation (in middle ring): if one side of the ring explains the
    # candidate well, the candidate is likely an edge/boundary of a normal background region!
    pr, pc = region.peak_rc
    mid_ring = ring_masks[1] if np.sum(ring_masks[1]) >= 16 else ring_masks[0]
    sector_dists: List[float] = []
    if np.sum(mid_ring) >= 8:
        rc_ring = np.argwhere(mid_ring)
        angles = np.arctan2(rc_ring[:, 0] - pr, rc_ring[:, 1] - pc)
        bins = np.floor((angles + np.pi) / (2.0 * np.pi / 8.0)).astype(int) % 8
        for s_idx in range(8):
            sel = rc_ring[bins == s_idx]
            if sel.shape[0] < 2:
                continue
            s_med = np.median(ctx.x_robust[sel[:, 0], sel[:, 1], :], axis=0)
            dist = float(np.sqrt(np.mean((c_med - s_med) ** 2)))
            sector_dists.append(dist)

    if len(sector_dists) >= 3:
        min_sec = float(np.min(sector_dists))
        med_sec = float(np.median(sector_dists)) + 1e-12
        # High edge_explanation means one directional sector matches candidate much better than median
        edge_explanation = float(np.clip(1.0 - min_sec / med_sec, 0.0, 1.0))
        best_sector_dist = min_sec
    else:
        edge_explanation = 0.0
        best_sector_dist = float("inf")

    # Non-local background repetition: how many spatially separated patches (>12px away) match c_med?
    # Subsample grid with stride 3 for fast O(1ms) check
    ys = np.arange(0, h, 3)
    xs = np.arange(0, w, 3)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    far = np.hypot(gy - pr, gx - pc) > 12.0
    far_coords = np.column_stack((gy[far], gx[far]))
    if far_coords.shape[0] > 0:
        far_specs = ctx.x_robust[far_coords[:, 0], far_coords[:, 1], :]
        f_nrms = np.linalg.norm(far_specs, axis=1) + 1e-12
        cos_far = (far_specs @ c_med) / (f_nrms * c_nrm)
        l2_far = np.sqrt(np.mean((far_specs - c_med[None, :]) ** 2, axis=1))
        # Count distinct matches with high cosine (>0.90) and low L2 (<1.2)
        n_repeated = int(np.sum((cos_far >= 0.90) & (l2_far <= 1.2)))
    else:
        n_repeated = 0

    # Local robust contrast of anomaly score across rings
    ring_contrasts: List[float] = []
    med_s_core = float(np.median(score[core]))
    for rm in ring_masks:
        if np.sum(rm) < 8:
            ring_contrasts.append(0.0)
            continue
        s_ring = score[rm]
        med_r = float(np.median(s_ring))
        mad_r = 1.4826 * float(np.median(np.abs(s_ring - med_r))) + 1e-9
        ring_contrasts.append(float((med_s_core - med_r) / mad_r))

    return {
        "area_core": area_core,
        "area_support": area_supp,
        "area_fraction": float(area_supp / float(h * w)),
        "elongation": elong,
        "solidity": solidity,
        "spatial_cosine": spatial_cosine,
        "edge_explanation": edge_explanation,
        "best_sector_dist": best_sector_dist,
        "n_repeated_background": n_repeated,
        "multiscale_score_contrast": ring_contrasts,
        "touches_border": bool(
            np.any(supp[0, :]) or np.any(supp[-1, :]) or np.any(supp[:, 0]) or np.any(supp[:, -1])
        ),
    }


def extract_region_descriptors(
    scene: SceneData,
    ctx: SceneEvidenceContext,
    regions: List[CandidateRegion],
    primary_score: np.ndarray,
    grx0_score: np.ndarray,
    crd0_score: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Extract Metadata-Aware Spectral-Spatial Evidence Descriptors for all candidate regions."""
    h, w, b = ctx.x_native.shape
    valid = scene.valid_pixel_mask

    q_prim = compute_tail_probability(primary_score, valid)
    q_grx0 = compute_tail_probability(grx0_score, valid)
    q_crd0 = compute_tail_probability(crd0_score, valid) if crd0_score is not None else None

    all_cores = np.zeros((h, w), dtype=bool)
    for r in regions:
        all_cores |= r.core_mask

    ring_specs = [(1.0, 4.0), (4.0, 8.0), (8.0, 15.0)]
    descriptors: List[Dict[str, Any]] = []

    for reg in regions:
        dist_map = distance_transform_edt(~reg.support_mask)
        ring_masks: List[np.ndarray] = []
        for r_in, r_out in ring_specs:
            rm = (dist_map > r_in) & (dist_map <= r_out) & valid & (~all_cores)
            ring_masks.append(rm)

        c_native = np.median(ctx.x_native[reg.core_mask], axis=0)
        c_robust = np.median(ctx.x_robust[reg.core_mask], axis=0)

        ring_stats: List[Dict[str, Any]] = []
        best_diff_z: Optional[np.ndarray] = None

        for r_idx, rm in enumerate(ring_masks):
            n_ring = int(np.sum(rm))
            if n_ring < 16:
                ring_stats.append({"ring": r_idx, "available": False, "n_pixels": n_ring})
                continue

            a_native = np.median(ctx.x_native[rm], axis=0)
            mad_ring = 1.4826 * np.median(np.abs(ctx.x_native[rm] - a_native[None, :]), axis=0)
            d_ring = np.maximum.reduce([mad_ring, 0.1 * ctx.band_scale, np.full(b, ctx.eps_x)])

            diff_z = (c_native - a_native) / d_ring
            if best_diff_z is None:
                best_diff_z = diff_z

            d_rms = float(np.sqrt(np.mean(np.minimum(diff_z * diff_z, 64.0))))
            d_peak = float(np.max(np.abs(diff_z)))
            f_gt3 = float(np.mean(np.abs(diff_z) > 3.0))

            mat = _material_residual_decomp(c_native, a_native, d_ring)
            sam, log_bright = _compute_sam_and_brightness_ratio(c_native, a_native)

            ring_stats.append(
                {
                    "ring": r_idx,
                    "available": True,
                    "n_pixels": n_ring,
                    "d_rms": d_rms,
                    "d_peak": d_peak,
                    "frac_gt3": f_gt3,
                    "e_mat": mat["e_mat"],
                    "eta": mat["eta"],
                    "gain_g": mat["g"],
                    "offset_b": mat["b"],
                    "sam_rad": sam,
                    "brightness_log_ratio": log_bright,
                }
            )

        if best_diff_z is None:
            best_diff_z = c_robust

        rough = _spectral_roughness_and_impulse(best_diff_z)
        stripe = _compute_2d_fft_stripe_evidence(ctx.pc1_map, reg.support_mask, reg.peak_rc)
        spatial = _compute_spatial_and_edge_evidence(ctx, reg, primary_score, ring_masks)

        avail_rings = [rs for rs in ring_stats if rs.get("available")]
        n_strong_mat_rings = sum(
            1 for rs in avail_rings if rs["e_mat"] >= 2.2 and rs["eta"] >= 0.30
        )
        n_gain_only_rings = sum(1 for rs in avail_rings if rs["eta"] <= 0.18)
        med_e_mat = float(np.median([rs["e_mat"] for rs in avail_rings])) if avail_rings else 0.0
        med_eta = float(np.median([rs["eta"] for rs in avail_rings])) if avail_rings else 0.0
        med_d_rms = float(np.median([rs["d_rms"] for rs in avail_rings])) if avail_rings else 0.0
        sam_vals = [rs["sam_rad"] for rs in avail_rings if rs.get("sam_rad") is not None]
        med_sam = float(np.median(sam_vals)) if sam_vals else None

        bright_pct = float(np.median(ctx.brightness_pct[reg.core_mask]))
        q_p_core = float(np.min(q_prim[reg.core_mask]))
        q_g0_core = float(np.min(q_grx0[reg.core_mask]))
        q_c0_core = float(np.min(q_crd0[reg.core_mask])) if q_crd0 is not None else None

        descriptors.append(
            {
                "region_id": reg.region_id,
                "peak_rc": list(reg.peak_rc),
                "scale_support": len(reg.scales),
                "source_channels": list(reg.source_channels),
                "metadata": {
                    "spectral_axis": scene.metadata.spectral_axis,
                    "wavelength_nm_available": scene.metadata.wavelength_nm_available,
                    "has_negative": ctx.has_negative,
                    "continuum_available": ctx.continuum_allowed,
                    "continuum_unavailable_reason": ctx.continuum_reason,
                },
                "spectral": {
                    "n_available_rings": len(avail_rings),
                    "n_strong_material_rings": n_strong_mat_rings,
                    "n_gain_only_rings": n_gain_only_rings,
                    "median_d_rms": med_d_rms,
                    "median_e_mat": med_e_mat,
                    "median_eta": med_eta,
                    "median_sam_rad": med_sam,
                    "brightness_percentile": bright_pct,
                    **rough,
                    "ring_details": ring_stats,
                },
                "spatial": spatial,
                "artifact": stripe,
                "detector": {
                    "q_primary": q_p_core,
                    "q_grx0": q_g0_core,
                    "q_crd0": q_c0_core,
                },
            }
        )

    return descriptors
