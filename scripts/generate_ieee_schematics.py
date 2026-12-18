"""Generate publication-grade IEEE TIP 3D isometric schematics with embedded real
hyperspectral visuals (ABU-Airport-2 pseudo-RGB, GRX / IRW-GRX / PSR-Agent score maps,
and purified weight maps).

Design Language (IEEE TIP / Nature-Grade Refined Academic Aesthetics):
- Thin crisp black strokes (#000000, lw=0.65-0.90)
- Pure black Times New Roman typography (STIX math)
- Transparent / white outer module containers (zero heavy background tinting)
- True aspect-ratio corrected 3D geometry (heraldic shields, semicircular dials, square padlocks)
- Soft architectural drop shadows & 3-tone isometric 3D lighting
- Understated Morandi-academic palette + muted spectral wavelength rim on 3D HSI cubes
- Real embedded hyperspectral data thumbnails & rich visual micro-icons replacing text walls

Outputs:
1. fig_principle.pdf/.png
2. fig_architecture.pdf/.png
3. fig_mod1_bridge.pdf/.png
4. fig_mod2_agent.pdf/.png
5. fig_mod3_safeguard.pdf/.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
    Wedge,
)
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import CodexCLIBackend, PhysicsBackend  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.grx import fit_weighted_grx, run_irw_grx_baseline  # noqa: E402
from src.metrics.evaluation import frozen_minmax_normalize  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402

FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = REPO_ROOT / "data" / "manifest.yaml"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "text.color": "#000000",
    "axes.edgecolor": "#000000",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLK = "#000000"
SHADOW_COL = "#1E293B"

# Refined Morandi-Academic 3-tone palette (light / mid / dark for 3D lighting)
PAL = {
    "blue_xl": "#F2F7FB",
    "blue_l": "#E1EDF7",
    "blue_m": "#BBD5EC",
    "blue_d": "#78A3CA",
    "blue_dd": "#36618C",

    "teal_xl": "#EFF7F4",
    "teal_l": "#DCEEE8",
    "teal_m": "#AED6C8",
    "teal_d": "#64A38E",
    "teal_dd": "#236B56",

    "rose_xl": "#FBF1F1",
    "rose_l": "#F5DFDF",
    "rose_m": "#E4B8B8",
    "rose_d": "#C47575",
    "rose_dd": "#963838",

    "lav_xl": "#F5F3FB",
    "lav_l": "#E8E3F6",
    "lav_m": "#CBC1E8",
    "lav_d": "#9082BF",
    "lav_dd": "#514380",

    "sand_xl": "#FBF7EC",
    "sand_l": "#F5EBD2",
    "sand_m": "#E5CFA0",
    "sand_d": "#C5A058",
    "sand_dd": "#85621E",

    "slate_l": "#F1F5F9",
    "slate_m": "#CBD5E1",
    "slate_d": "#64748B",
}

# Custom understated academic heatmap (deep slate-navy -> teal -> warm amber -> bright gold)
CMAP_SCORE = LinearSegmentedColormap.from_list(
    "academic_score",
    ["#142033", "#1F4368", "#35788C", "#6EA88C", "#DCB963", "#FFF2B2"],
)
CMAP_WEIGHT = LinearSegmentedColormap.from_list(
    "academic_weight",
    ["#2B5B84", "#7CA5C7", "#ECEFF2", "#D9A08B", "#A64444"],
)
SPECTRAL_SLICE_COLORS = [
    "#7D9BC1", "#85AEC8", "#8ABEB9", "#98C9A9",
    "#BDD19C", "#D8CC94", "#DFB78D", "#D5968D",
]


def _enhance_thumb(score_map: np.ndarray, hi_pct: float = 99.6, gamma: float = 0.44) -> np.ndarray:
    """High-clarity monotonic thumbnail contrast stretch so aircraft & glare read crisply at small print sizes."""
    lo = float(np.percentile(score_map, 5.0))
    hi = float(np.percentile(score_map, hi_pct))
    norm = np.clip((score_map - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return np.power(norm, gamma)


# =============================================================================
# Real Hyperspectral Data Loader for Authentic Embedded Thumbnails
# =============================================================================
def _load_real_assets() -> Dict[str, np.ndarray]:
    """Load ABU-Airport-2 pseudo-RGB, GT, GRX, IRW-GRX, PSR-Agent-E score & weight maps."""
    scene = load_scene_for_inference("abu-airport-2", MANIFEST, REPO_ROOT)
    gt = load_gt_for_evaluation("abu-airport-2", MANIFEST, REPO_ROOT)
    valid = scene.valid_pixel_mask

    # False-color pseudo-RGB from well-separated spectral bands
    B = scene.cube.shape[2]
    b_idx = [int(0.75 * (B - 1)), int(0.50 * (B - 1)), int(0.20 * (B - 1))]
    rgb = np.stack([scene.cube[:, :, i] for i in b_idx], axis=-1).astype(np.float64)
    for c in range(3):
        p2, p98 = np.percentile(rgb[:, :, c], [2, 98])
        rgb[:, :, c] = np.clip((rgb[:, :, c] - p2) / max(p98 - p2, 1e-12), 0.0, 1.0)

    # Real GRX, CRD & IRW-GRX maps
    grx_res = fit_weighted_grx(scene.cube, valid_mask=valid, rho=0.01)
    crd_res = fit_weighted_crd(scene.cube, valid_mask=valid, win_out=11, win_in=5, reg_lambda=1e-2)
    irw_res, _ = run_irw_grx_baseline(scene.cube, valid_mask=valid, n_iters=3, rho=0.01)

    # Real PSR-Agent-E (replay_strict -> fallback PhysicsBackend if cache absent)
    cache_dir = REPO_ROOT / "results" / "cache"
    cfg = PSRConfig(max_outer_iters=3, w_max=1.5, enable_paired_enhancement=True)
    try:
        backend = CodexCLIBackend(cache_dir=cache_dir, model="gpt-6.2-sol", reasoning_effort="medium", mode="replay_strict")
        psr_res = run_psr_grx(scene, backend, cfg=cfg, auxiliary_crd_scores=crd_res.scores)
    except Exception:
        psr_res = run_psr_grx(scene, PhysicsBackend(), cfg=cfg, auxiliary_crd_scores=crd_res.scores)

    s0_vis = _enhance_thumb(frozen_minmax_normalize(grx_res.scores), hi_pct=99.6, gamma=0.45)
    s_irw_vis = _enhance_thumb(frozen_minmax_normalize(irw_res.scores), hi_pct=99.7, gamma=0.42)
    s_psr_vis = _enhance_thumb(frozen_minmax_normalize(psr_res.final_raw_scores), hi_pct=99.6, gamma=0.45)
    w_map = psr_res.final_weights

    # Real 2D FFT log magnitude of middle spectral band
    band0 = scene.cube[:, :, B // 2].astype(np.float64)
    band0 = band0 - band0.mean()
    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(band0))))
    fft_mag = (fft_mag - fft_mag.min()) / (fft_mag.max() - fft_mag.min() + 1e-8)

    return {
        "rgb": rgb,
        "gt": gt.astype(np.float64),
        "s0": s0_vis,
        "s_irw": s_irw_vis,
        "s_psr": s_psr_vis,
        "w_map": w_map,
        "fft": fft_mag,
    }


def _fig_aspect(ax) -> float:
    """Return physical width/height ratio of the figure so circular/square icons never stretch."""
    fw, fh = ax.figure.get_size_inches()
    return float(fw / fh)


# =============================================================================
# High-Craft 3D Vector & Shadow Primitives (Aspect-Ratio Exact)
# =============================================================================
def _shadow_card(
    ax, x: float, y: float, w: float, h: float,
    title: str = "", accent: str | None = None, fc: str = "#FFFFFF",
    lw: float = 0.80, r: float = 0.011, title_fs: float = 10.8,
    shadow: bool = True, ls: str = "-", zorder: float = 2.0,
    hdr_h: float | None = None,
) -> float:
    """Draw a sleek floating card with soft architectural drop shadow and thin accent header."""
    if shadow and fc != "none":
        sh = FancyBboxPatch(
            (x + 0.0042, y - 0.0062), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=SHADOW_COL, edgecolor="none", alpha=0.075, zorder=zorder - 0.4,
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=BLK, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    body_top = y + h
    if title:
        hh = hdr_h if hdr_h is not None else min(h * 0.22, 0.054)
        body_top = y + h - hh
        if accent:
            hp = FancyBboxPatch(
                (x, body_top), w, hh,
                boxstyle=f"round,pad=0.0,rounding_size={r}",
                facecolor=accent, edgecolor="none", zorder=zorder + 0.2,
            )
            ax.add_patch(hp)
            ax.add_patch(Rectangle(
                (x + 0.001, body_top), w - 0.002, min(r, hh * 0.45),
                facecolor=accent, edgecolor="none", zorder=zorder + 0.22,
            ))
            ax.plot([x, x + w], [body_top, body_top], color=BLK, lw=0.60, zorder=zorder + 0.5)
            p_top = FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={r}",
                facecolor="none", edgecolor=BLK, linewidth=lw, linestyle=ls, zorder=zorder + 0.6,
            )
            ax.add_patch(p_top)
        ax.text(
            x + w / 2, body_top + hh / 2, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=BLK, zorder=zorder + 0.9,
        )
    return body_top


def _floating_badge(
    ax, x: float, y: float, text: str, fc: str = "#FFFFFF",
    fs: float = 11.2, pad: float = 0.20, lw: float = 0.78,
    ha: str = "left", zorder: float = 6.0,
) -> None:
    ax.text(
        x, y, text, ha=ha, va="center", fontsize=fs, fontweight="bold", color=BLK,
        bbox=dict(boxstyle=f"round,pad={pad}", fc=fc, ec=BLK, lw=lw),
        zorder=zorder,
    )


def _arr(
    ax, p1: Tuple[float, float], p2: Tuple[float, float],
    lw: float = 0.90, rad: float = 0.0, ls: str = "-",
    color: str = BLK, label: str = "", lpos: Tuple[float, float] | None = None,
    fs: float = 9.6, zorder: float = 6.0, head: Tuple[float, float] = (4.6, 2.7),
) -> None:
    a = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    if label:
        lx, ly = lpos if lpos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.02)
        ax.text(
            lx, ly, label, ha="center", va="center", fontsize=fs,
            color=BLK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.95),
            zorder=zorder + 1.0,
        )


def _draw_3d_prism(
    ax, x: float, y: float, fw: float, fh: float, dx: float, dy: float,
    fc_front: str, fc_top: str, fc_side: str, lw: float = 0.70,
    shadow: bool = False, zorder: float = 4.0,
) -> None:
    if shadow:
        sh = [
            (x + 0.005, y - 0.006),
            (x + fw + 0.005, y - 0.006),
            (x + fw + dx + 0.005, y + dy - 0.006),
            (x + dx + 0.005, y + dy - 0.006),
        ]
        ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.10, zorder=zorder - 0.3))
    front = [(x, y), (x + fw, y), (x + fw, y + fh), (x, y + fh)]
    top = [(x, y + fh), (x + fw, y + fh), (x + fw + dx, y + fh + dy), (x + dx, y + fh + dy)]
    side = [(x + fw, y), (x + fw + dx, y + dy), (x + fw + dx, y + fh + dy), (x + fw, y + fh)]
    ax.add_patch(Polygon(top, closed=True, facecolor=fc_top, edgecolor=BLK, lw=lw, zorder=zorder))
    ax.add_patch(Polygon(side, closed=True, facecolor=fc_side, edgecolor=BLK, lw=lw, zorder=zorder))
    ax.add_patch(Polygon(front, closed=True, facecolor=fc_front, edgecolor=BLK, lw=lw, zorder=zorder + 0.1))


def _draw_real_3d_hsi_cube(
    ax, x: float, y: float, w: float, h: float, rgb_img: np.ndarray,
    label_dims: bool = True, fs: float = 9.0, zorder: float = 4.0,
) -> None:
    """Museum-grade 3D isometric Hyperspectral Cube with REAL pseudo-RGB front face
    and multi-band muted spectral wavelength slices along the depth axis."""
    fw, fh = w * 0.62, h * 0.68
    dx, dy = w * 0.36, h * 0.30
    asp = _fig_aspect(ax)

    # Soft ground drop shadow
    sh = [
        (x + 0.006, y - 0.008),
        (x + fw + 0.006, y - 0.008),
        (x + fw + dx + 0.006, y + dy - 0.008),
        (x + dx + 0.006, y + dy - 0.008),
    ]
    ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.11, zorder=zorder - 0.3))

    n_sl = len(SPECTRAL_SLICE_COLORS)
    for k, col in enumerate(SPECTRAL_SLICE_COLORS):
        f0, f1 = k / n_sl, (k + 1) / n_sl
        ox0, oy0 = dx * f0, dy * f0
        ox1, oy1 = dx * f1, dy * f1
        top_sl = [
            (x + ox0, y + fh + oy0), (x + fw + ox0, y + fh + oy0),
            (x + fw + ox1, y + fh + oy1), (x + ox1, y + fh + oy1),
        ]
        side_sl = [
            (x + fw + ox0, y + oy0), (x + fw + ox1, y + oy1),
            (x + fw + ox1, y + fh + oy1), (x + fw + ox0, y + fh + oy0),
        ]
        ax.add_patch(Polygon(top_sl, closed=True, facecolor=col, edgecolor="none", alpha=0.72, zorder=zorder))
        ax.add_patch(Polygon(side_sl, closed=True, facecolor=col, edgecolor="none", alpha=0.90, zorder=zorder))
        if k > 0:
            ax.plot([x + ox0, x + fw + ox0], [y + fh + oy0, y + fh + oy0],
                    color=BLK, lw=0.32, alpha=0.45, zorder=zorder + 0.15)
            ax.plot([x + fw + ox0, x + fw + ox0], [y + oy0, y + fh + oy0],
                    color=BLK, lw=0.32, alpha=0.45, zorder=zorder + 0.15)

    top_all = [(x, y + fh), (x + fw, y + fh), (x + fw + dx, y + fh + dy), (x + dx, y + fh + dy)]
    side_all = [(x + fw, y), (x + fw + dx, y + dy), (x + fw + dx, y + fh + dy), (x + fw, y + fh)]
    ax.add_patch(Polygon(top_all, closed=True, facecolor="none", edgecolor=BLK, lw=0.75, zorder=zorder + 0.25))
    ax.add_patch(Polygon(side_all, closed=True, facecolor="none", edgecolor=BLK, lw=0.75, zorder=zorder + 0.25))

    ax.imshow(rgb_img, extent=(x, x + fw, y, y + fh), aspect="auto", interpolation="bilinear", zorder=zorder + 0.2)
    ax.add_patch(Rectangle((x, y), fw, fh, facecolor="none", edgecolor=BLK, lw=0.80, zorder=zorder + 0.35))

    # True circular target reticle on aircraft
    tx, ty = x + fw * 0.45, y + fh * 0.49
    ry_c = fh * 0.15
    rx_c = ry_c / asp
    ax.add_patch(Ellipse((tx, ty), rx_c * 2, ry_c * 2, facecolor="none", edgecolor="#FFFFFF", lw=1.1, zorder=zorder + 0.4))
    ax.add_patch(Ellipse((tx, ty), rx_c * 2, ry_c * 2, facecolor="none", edgecolor=PAL["rose_dd"], lw=0.68, ls="--", zorder=zorder + 0.45))

    if label_dims:
        ax.text(x + fw * 0.5, y - h * 0.07, "$W$", ha="center", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)
        ax.text(x - w * 0.06, y + fh * 0.5, "$H$", ha="right", va="center", fontsize=fs, color=BLK, zorder=zorder + 1)
        ax.text(x + fw + dx * 0.65, y + dy * 0.22, "$B$", ha="left", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)


def _draw_real_map_card(
    ax, x: float, y: float, w: float, h: float, img: np.ndarray, cmap,
    caption: str = "", fs: float = 8.6, vmin: float = 0.0, vmax: float = 1.0,
    zorder: float = 4.0, cap_dy: float = 0.009,
) -> None:
    ax.add_patch(Rectangle((x + 0.0032, y - 0.0048), w, h, facecolor=SHADOW_COL, edgecolor="none", alpha=0.13, zorder=zorder - 0.2))
    ax.imshow(img, extent=(x, x + w, y, y + h), cmap=cmap, vmin=vmin, vmax=vmax,
              aspect="auto", interpolation="bilinear", zorder=zorder)
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=BLK, lw=0.75, zorder=zorder + 0.2))
    if caption:
        ax.text(x + w / 2, y - cap_dy, caption, ha="center", va="top", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 0.5)


def _draw_3d_bar_prisms(
    ax, x: float, y: float, w: float, h: float,
    vals: list[float], palettes: list[Tuple[str, str, str]], labels: list[str],
    fs: float = 9.0, alert_idx: int | None = None, alert_txt: str = "",
    zorder: float = 4.0,
) -> None:
    dx, dy = w * 0.075, h * 0.10
    floor = [(x - 0.004, y), (x + w, y), (x + w + dx, y + dy * 1.1), (x + dx - 0.004, y + dy * 1.1)]
    ax.add_patch(Polygon(floor, closed=True, facecolor=PAL["slate_l"], edgecolor=BLK, lw=0.55, zorder=zorder - 0.1))

    n = len(vals)
    slot = w / n
    bw = slot * 0.54
    for i, (v, (c1, c2, c3), lb) in enumerate(zip(vals, palettes, labels)):
        bx = x + i * slot + (slot - bw) * 0.42
        bh = max(v * h * 0.80, h * 0.04)
        _draw_3d_prism(ax, bx, y + dy * 0.25, bw, bh, dx * 0.72, dy * 0.72, c1, c2, c3, lw=0.65, zorder=zorder + 0.3 + i * 0.05)
        ax.text(bx + bw / 2, y - 0.009, lb, ha="center", va="top", fontsize=fs,
                fontweight="bold" if i == alert_idx else "normal", color=BLK, zorder=zorder + 1.0)
        if alert_idx == i and alert_txt:
            ax.text(
                bx + bw / 2 + dx * 0.3, y + dy * 0.95 + bh + 0.011, alert_txt,
                ha="center", va="bottom", fontsize=fs - 0.3, fontweight="bold", color=PAL["rose_dd"],
                zorder=zorder + 1.2,
            )


def _draw_3d_feature_pyramid(ax, x: float, y: float, w: float, h: float, zorder: float = 4.0) -> None:
    fills = [PAL["blue_l"], PAL["blue_m"], PAL["teal_l"], PAL["teal_m"]]
    cx = x + w * 0.50
    peak_pts = []
    for k in range(4):
        scale = 1.0 - 0.15 * k
        pw = w * 0.72 * scale
        sk = w * 0.26 * scale
        ph = h * 0.23 * scale
        by = y + k * (h * 0.225)
        sh = [
            (cx - pw / 2 - sk * 0.42 + 0.004, by - 0.005),
            (cx + pw / 2 - sk * 0.42 + 0.004, by - 0.005),
            (cx + pw / 2 + sk * 0.58 + 0.004, by + ph - 0.005),
            (cx - pw / 2 + sk * 0.58 + 0.004, by + ph - 0.005),
        ]
        ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.09, zorder=zorder + k * 0.3 - 0.1))
        poly = [
            (cx - pw / 2 - sk * 0.42, by),
            (cx + pw / 2 - sk * 0.42, by),
            (cx + pw / 2 + sk * 0.58, by + ph),
            (cx - pw / 2 + sk * 0.58, by + ph),
        ]
        ax.add_patch(Polygon(poly, closed=True, facecolor=fills[k], edgecolor=BLK, lw=0.68, alpha=0.94, zorder=zorder + k * 0.3))
        px, py = cx + sk * 0.08, by + ph * 0.50
        peak_pts.append((px, py))
        ax.add_patch(Ellipse((px, py), pw * 0.34, ph * 0.46, facecolor=PAL["rose_m"], edgecolor=BLK, lw=0.45, alpha=0.80, zorder=zorder + k * 0.3 + 0.08))
        ax.add_patch(Ellipse((px, py), pw * 0.14, ph * 0.20, facecolor=PAL["rose_d"], edgecolor=BLK, lw=0.45, zorder=zorder + k * 0.3 + 0.12))
    ax.plot([p[0] for p in peak_pts], [p[1] for p in peak_pts], color=BLK, lw=0.60, ls=":", zorder=zorder + 1.8)


def _draw_3d_radar_rings(ax, cx: float, cy: float, ry: float, tilt: float = 0.72, zorder: float = 4.0) -> None:
    """True aspect-corrected tilted concentric target-annulus scanner."""
    asp = _fig_aspect(ax)
    rx = ry / asp / tilt  # slightly wider horizontally to create crisp 3D disc perspective
    ax.add_patch(Ellipse((cx + 0.0025, cy - 0.0045), rx * 2.02, ry * 2.02, facecolor=SHADOW_COL, edgecolor="none", alpha=0.08, zorder=zorder - 0.2))
    rings = [
        (1.00, ":", PAL["blue_xl"]),
        (0.70, "--", PAL["blue_l"]),
        (0.42, "-", PAL["teal_l"]),
    ]
    for frac, ls, fc in rings:
        ax.add_patch(Ellipse((cx, cy), rx * 2 * frac, ry * 2 * frac, facecolor=fc, edgecolor=BLK, lw=0.65, linestyle=ls, zorder=zorder))
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ax.plot([cx + rx * 0.20 * np.cos(ang), cx + rx * 0.98 * np.cos(ang)],
                [cy + ry * 0.20 * np.sin(ang), cy + ry * 0.98 * np.sin(ang)],
                color=BLK, lw=0.35, alpha=0.45, zorder=zorder + 0.2)
    ax.add_patch(Ellipse((cx, cy), rx * 0.32, ry * 0.34, facecolor=PAL["rose_d"], edgecolor=BLK, lw=0.70, zorder=zorder + 0.5))
    ax.add_patch(Ellipse((cx, cy + ry * 0.05), rx * 0.14, ry * 0.13, facecolor="#FFFFFF", edgecolor="none", alpha=0.48, zorder=zorder + 0.6))


def _draw_mini_spectrum(ax, x: float, y: float, w: float, h: float, is_target: bool = True, zorder: float = 4.0) -> None:
    ax.add_patch(Rectangle((x + 0.0025, y - 0.0035), w, h, facecolor=SHADOW_COL, edgecolor="none", alpha=0.07, zorder=zorder - 0.2))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=BLK, lw=0.68, zorder=zorder))
    for g in [0.33, 0.67]:
        ax.plot([x, x + w], [y + h * g, y + h * g], color=PAL["slate_m"], lw=0.38, ls=":", zorder=zorder + 0.1)
    t = np.linspace(0.03, 0.97, 40)
    bg = 0.26 + 0.44 * np.exp(-((t - 0.34) / 0.26) ** 2) + 0.12 * np.sin(6 * t) * 0.28
    if is_target:
        cand = bg * 1.08 + 0.30 * np.exp(-((t - 0.70) / 0.13) ** 2) - 0.16 * np.exp(-((t - 0.24) / 0.10) ** 2)
        fit = bg * 1.14
        c_col, f_col = PAL["teal_dd"], PAL["teal_m"]
    else:
        cand = bg * 1.32 + 0.04
        fit = bg * 1.32 + 0.032
        c_col, f_col = PAL["rose_dd"], PAL["rose_m"]
    lo = min(bg.min(), cand.min(), fit.min())
    hi = max(bg.max(), cand.max(), fit.max()) + 1e-6
    yn = lambda a: y + (0.12 + 0.76 * (a - lo) / (hi - lo)) * h
    xs = x + t * w
    ax.fill_between(xs, yn(cand), yn(fit), color=f_col, alpha=0.65, zorder=zorder + 0.25)
    ax.plot(xs, yn(fit), color=BLK, ls="--", lw=0.80, zorder=zorder + 0.4)
    ax.plot(xs, yn(cand), color=c_col, lw=1.35, zorder=zorder + 0.6)


def _draw_3d_llm_prism(ax, x: float, y: float, w: float, h: float, title: str = "", title_pos: str = "top", fs: float = 9.0, zorder: float = 4.0) -> None:
    """3-layer levitating 3D isometric Transformer/Agent core with aspect-true attention nodes."""
    asp = _fig_aspect(ax)
    cx = x + w * 0.50
    pw, sk, ph = w * 0.72, w * 0.24, h * 0.24
    fills = [PAL["lav_l"], PAL["lav_m"], PAL["lav_xl"]]
    for k in range(3):
        by = y + k * (h * 0.25)
        sh = [
            (cx - pw / 2 - sk * 0.4 + 0.0035, by - 0.0045),
            (cx + pw / 2 - sk * 0.4 + 0.0035, by - 0.0045),
            (cx + pw / 2 + sk * 0.6 + 0.0035, by + ph - 0.0045),
            (cx - pw / 2 + sk * 0.6 + 0.0035, by + ph - 0.0045),
        ]
        ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.09, zorder=zorder + k * 0.3 - 0.1))
        thick = h * 0.048
        edge = [
            (cx - pw / 2 - sk * 0.4, by - thick),
            (cx + pw / 2 - sk * 0.4, by - thick),
            (cx + pw / 2 - sk * 0.4, by),
            (cx - pw / 2 - sk * 0.4, by),
        ]
        ax.add_patch(Polygon(edge, closed=True, facecolor=PAL["lav_d"], edgecolor=BLK, lw=0.55, zorder=zorder + k * 0.3))
        poly = [
            (cx - pw / 2 - sk * 0.4, by),
            (cx + pw / 2 - sk * 0.4, by),
            (cx + pw / 2 + sk * 0.6, by + ph),
            (cx - pw / 2 + sk * 0.6, by + ph),
        ]
        ax.add_patch(Polygon(poly, closed=True, facecolor=fills[k], edgecolor=BLK, lw=0.68, zorder=zorder + k * 0.3 + 0.05))
        if k == 2:
            nodes = [
                (cx - pw * 0.24, by + ph * 0.46),
                (cx + 0.02 * pw, by + ph * 0.56),
                (cx + pw * 0.28, by + ph * 0.48),
            ]
            for n1, n2 in [(nodes[0], nodes[1]), (nodes[1], nodes[2]), (nodes[0], nodes[2])]:
                a = FancyArrowPatch(n1, n2, connectionstyle="arc3,rad=-0.28",
                                    arrowstyle="-", color=PAL["lav_dd"], lw=0.72, zorder=zorder + 1.1)
                ax.add_patch(a)
            nr_y = h * 0.055
            nr_x = nr_y / asp
            for nx, ny in nodes:
                ax.add_patch(Ellipse((nx, ny), nr_x * 2, nr_y * 2, facecolor=PAL["lav_d"], edgecolor=BLK, lw=0.55, zorder=zorder + 1.2))
    if title:
        if title_pos == "top":
            ax.text(cx, y + h * 0.88, title, ha="center", va="bottom", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 1.5)
        else:
            ax.text(cx, y - h * 0.12, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 1.5)


def _draw_3d_physics_block(ax, x: float, y: float, w: float, h: float, title: str = "", title_pos: str = "top", fs: float = 9.0, zorder: float = 4.0) -> None:
    fw, fh_single = w * 0.72, h * 0.19
    dx, dy = w * 0.22, h * 0.13
    colors = [
        (PAL["blue_l"], PAL["blue_xl"], PAL["blue_d"]),
        (PAL["teal_l"], PAL["teal_xl"], PAL["teal_d"]),
        (PAL["blue_m"], PAL["blue_l"], PAL["blue_d"]),
    ]
    for k, (c1, c2, c3) in enumerate(colors):
        _draw_3d_prism(ax, x + w * 0.03, y + k * (h * 0.25), fw, fh_single, dx, dy, c1, c2, c3,
                       lw=0.65, shadow=(k == 0), zorder=zorder + k * 0.2)
    if title:
        if title_pos == "top":
            ax.text(x + w * 0.50, y + h * 0.88, title, ha="center", va="bottom", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 1.5)
        else:
            ax.text(x + w * 0.48, y - h * 0.12, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 1.5)


def _draw_3d_vault_cylinder(
    ax, x: float, y: float, w: float, h: float, label: str = "SHA-256", fs: float = 8.6, zorder: float = 4.0
) -> None:
    """3D specular-shaded cylindrical replay vault with smooth curved lower rim clipping."""
    eh = h * 0.24
    cx = x + w / 2
    yb = y + eh / 2
    yt = y + h - eh / 2

    # Drop shadow
    ax.add_patch(Ellipse((cx + 0.0035, yb - 0.005), w * 1.04, eh * 1.06,
                         facecolor=SHADOW_COL, edgecolor="none", alpha=0.11, zorder=zorder - 0.2))

    # Build exact curved cylinder body clip polygon (curved lower rim + vertical sides + top)
    th_bot = np.linspace(np.pi, 2 * np.pi, 40)
    bot_pts = [(cx + (w / 2) * np.cos(t), yb + (eh / 2) * np.sin(t)) for t in th_bot]
    body_poly = Polygon([(x, yt)] + bot_pts + [(x + w, yt)], closed=True, facecolor="none", edgecolor="none")
    ax.add_patch(body_poly)

    # Smooth vertical specular gradient strips clipped strictly to curved cylinder silhouette!
    strip_cols = [
        "#82B2A2", "#95C2B3", "#AED6C8", "#CBE8DF", "#E5F5F0", "#F8FCFB",
        "#E6F5F0", "#D1ECE3", "#B9DFD3", "#A4D1C2", "#92C2B2", "#83B3A3", "#77A696", "#6D9C8C",
    ]
    sw = w / len(strip_cols)
    for i, sc in enumerate(strip_cols):
        r_strip = Rectangle((x + i * sw, y), sw + 0.0006, h, facecolor=sc, edgecolor="none", zorder=zorder + 0.1)
        r_strip.set_clip_path(body_poly)
        ax.add_patch(r_strip)

    # Subtle platter divider arcs
    for frac in [0.38, 0.68]:
        ay = yb + (yt - yb) * frac
        ax.add_patch(Arc((cx, ay), w, eh * 0.72, theta1=180, theta2=360,
                         edgecolor=BLK, lw=0.40, alpha=0.45, zorder=zorder + 0.25))

    # Crisp thin black outline of curved bottom rim, vertical sides, & top cap
    ax.add_patch(Arc((cx, yb), w, eh, theta1=180, theta2=360, edgecolor=BLK, lw=0.78, zorder=zorder + 0.35))
    ax.plot([x, x], [yb, yt], color=BLK, lw=0.78, zorder=zorder + 0.35)
    ax.plot([x + w, x + w], [yb, yt], color=BLK, lw=0.78, zorder=zorder + 0.35)
    ax.add_patch(Ellipse((cx, yt), w, eh, facecolor=PAL["teal_xl"], edgecolor=BLK, lw=0.78, zorder=zorder + 0.40))
    ax.add_patch(Ellipse((cx, yt), w * 0.64, eh * 0.54, facecolor="none", edgecolor=BLK, lw=0.42, alpha=0.42, zorder=zorder + 0.45))

    if label:
        ax.text(cx, y + h * 0.41, label, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=BLK, linespacing=1.08, zorder=zorder + 0.8)


def _draw_3d_shield(
    ax, cx: float, cy: float, ry: float, fc_l: str = PAL["teal_l"], fc_r: str = PAL["teal_m"],
    check: bool = True, zorder: float = 5.0,
) -> None:
    """Aspect-ratio true, crisp tall noble heraldic two-tone certification shield."""
    asp = _fig_aspect(ax)
    rx = ry / asp * 0.88  # classic heraldic width-to-height proportion (0.88:1)
    # Soft drop shadow
    sh = [
        (cx + 0.0025, cy + ry - 0.004),
        (cx - rx + 0.0025, cy + ry * 0.62 - 0.004),
        (cx - rx * 0.86 + 0.0025, cy - ry * 0.20 - 0.004),
        (cx + 0.0025, cy - ry - 0.004),
        (cx + rx * 0.86 + 0.0025, cy - ry * 0.20 - 0.004),
        (cx + rx + 0.0025, cy + ry * 0.62 - 0.004),
    ]
    ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.10, zorder=zorder - 0.2))
    left = [
        (cx, cy + ry), (cx - rx, cy + ry * 0.62),
        (cx - rx * 0.86, cy - ry * 0.20), (cx, cy - ry),
    ]
    right = [
        (cx, cy + ry), (cx + rx, cy + ry * 0.62),
        (cx + rx * 0.86, cy - ry * 0.20), (cx, cy - ry),
    ]
    ax.add_patch(Polygon(left, closed=True, facecolor=fc_l, edgecolor=BLK, lw=0.70, zorder=zorder))
    ax.add_patch(Polygon(right, closed=True, facecolor=fc_r, edgecolor=BLK, lw=0.70, zorder=zorder))
    if check:
        ax.plot([cx - rx * 0.42, cx - rx * 0.08, cx + rx * 0.48],
                [cy - ry * 0.02, cy - ry * 0.34, cy + ry * 0.32],
                color=BLK, lw=1.30, solid_capstyle="round", solid_joinstyle="round", zorder=zorder + 0.3)


def _draw_mini_gauge(
    ax, cx: float, cy: float, ry: float, val_frac: float = 0.56, label: str = "", fs: float = 8.4, zorder: float = 4.5
) -> None:
    """True circular semicircular drift gauge meter (aspect-corrected)."""
    asp = _fig_aspect(ax)
    rx = ry / asp
    # Draw smooth semicircular bands using explicit polygons (Wedge stretches under non-1:1 aspect!)
    def _band_poly(deg0: float, deg1: float, r_in: float, r_out: float):
        th_out = np.deg2rad(np.linspace(deg0, deg1, 28))
        th_in = np.deg2rad(np.linspace(deg1, deg0, 28))
        pts_out = [(cx + rx * r_out * np.cos(t), cy + ry * r_out * np.sin(t)) for t in th_out]
        pts_in = [(cx + rx * r_in * np.cos(t), cy + ry * r_in * np.sin(t)) for t in th_in]
        return pts_out + pts_in

    ax.add_patch(Polygon(_band_poly(46, 180, 0.62, 1.0), closed=True, facecolor=PAL["teal_m"], edgecolor=BLK, lw=0.60, zorder=zorder))
    ax.add_patch(Polygon(_band_poly(0, 46, 0.62, 1.0), closed=True, facecolor=PAL["rose_m"], edgecolor=BLK, lw=0.60, zorder=zorder))
    # Subtle ticks
    for deg in [0, 45, 90, 135, 180]:
        t = np.deg2rad(deg)
        ax.plot([cx + rx * 0.54 * np.cos(t), cx + rx * 0.62 * np.cos(t)],
                [cy + ry * 0.54 * np.sin(t), cy + ry * 0.62 * np.sin(t)],
                color=BLK, lw=0.55, zorder=zorder + 0.2)
    # Needle
    ang = np.deg2rad(180 - val_frac * 180)
    ax.plot([cx, cx + rx * 0.84 * np.cos(ang)], [cy, cy + ry * 0.84 * np.sin(ang)], color=BLK, lw=1.20, zorder=zorder + 0.4)
    ax.add_patch(Ellipse((cx, cy), rx * 0.26, ry * 0.26, facecolor=BLK, edgecolor=BLK, zorder=zorder + 0.5))
    if label:
        ax.text(cx, cy - ry * 0.34, label, ha="center", va="top", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 0.6)


def _draw_padlock(ax, cx: float, cy: float, ry: float, zorder: float = 7.0) -> None:
    """True aspect-corrected crisp security padlock icon."""
    asp = _fig_aspect(ax)
    rx = ry / asp
    # Shackle arc
    th = np.linspace(0, np.pi, 24)
    ax.plot(cx + rx * 0.54 * np.cos(th), cy + ry * 0.20 + ry * 0.72 * np.sin(th), color=BLK, lw=1.10, zorder=zorder)
    # Lock body
    ax.add_patch(FancyBboxPatch((cx - rx * 0.85, cy - ry * 0.82), rx * 1.70, ry * 1.10,
                                boxstyle="round,pad=0.0,rounding_size=0.003",
                                facecolor=PAL["sand_l"], edgecolor=BLK, lw=0.75, zorder=zorder + 0.1))
    # Keyhole
    ax.add_patch(Ellipse((cx, cy - ry * 0.24), rx * 0.32, ry * 0.30, facecolor=BLK, edgecolor="none", zorder=zorder + 0.2))
    ax.plot([cx, cx], [cy - ry * 0.26, cy - ry * 0.54], color=BLK, lw=1.0, zorder=zorder + 0.2)


def _draw_mini_roc(ax, x: float, y: float, w: float, h: float, zorder: float = 4.0) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#FFFFFF", edgecolor=BLK, lw=0.68, zorder=zorder))
    t = np.linspace(0, 1, 30)
    y_grx = 1.0 - np.exp(-3.4 * t)
    y_irw = 0.34 * (1.0 - np.exp(-2.6 * t))
    xs = x + (0.06 + 0.88 * t) * w
    ax.fill_between(xs, y + (0.08 + 0.82 * y_irw) * h, y + (0.08 + 0.82 * y_grx) * h,
                    color=PAL["rose_m"], alpha=0.50, zorder=zorder + 0.2)
    ax.plot(xs, y + (0.08 + 0.82 * y_grx) * h, color=PAL["blue_dd"], lw=1.25, zorder=zorder + 0.4)
    ax.plot(xs, y + (0.08 + 0.82 * y_irw) * h, color=PAL["rose_dd"], lw=1.25, ls="--", zorder=zorder + 0.5)
    _arr(ax, (x + w * 0.62, y + h * 0.72), (x + w * 0.62, y + h * 0.34), lw=0.85, color=PAL["rose_dd"], head=(3.4, 2.0), zorder=zorder + 0.7)


def _draw_probe_pulse(ax, x: float, y: float, w: float, h: float, zorder: float = 4.5) -> None:
    t = np.linspace(0, 1, 50)
    pulse = np.where((t > 0.24) & (t < 0.76), 0.80, 0.22)
    xs = x + t * w
    ys = y + pulse * h
    ax.plot([x, x + w], [y + 0.22 * h, y + 0.22 * h], color=PAL["slate_d"], lw=0.50, ls=":", zorder=zorder)
    ax.fill_between(xs, y + 0.22 * h, ys, color=PAL["lav_m"], alpha=0.65, zorder=zorder + 0.1)
    ax.plot(xs, ys, color=PAL["lav_dd"], lw=1.15, zorder=zorder + 0.3)


def _draw_3d_detector_suite(ax, x: float, y: float, w: float, h: float, zorder: float = 4.0) -> None:
    specs = [
        (0.00, 0.14, 0.90, PAL["teal_l"], PAL["teal_xl"], PAL["teal_d"]),
        (0.20, 0.12, 0.68, PAL["blue_l"], PAL["blue_xl"], PAL["blue_d"]),
        (0.39, 0.12, 0.48, PAL["sand_l"], PAL["sand_xl"], PAL["sand_d"]),
        (0.58, 0.12, 0.68, PAL["lav_l"], PAL["lav_xl"], PAL["lav_d"]),
        (0.77, 0.14, 0.90, PAL["teal_l"], PAL["teal_xl"], PAL["teal_d"]),
    ]
    dx, dy = w * 0.09, h * 0.16
    for xf, wf, hf, c1, c2, c3 in specs:
        fh = h * 0.78 * hf
        sy = y + (h * 0.78 - fh) / 2
        _draw_3d_prism(ax, x + w * xf, sy, w * wf, fh, dx, dy, c1, c2, c3, lw=0.62, shadow=True, zorder=zorder + xf)
    a = FancyArrowPatch((x + w * 0.08, y + h * 0.94), (x + w * 0.86, y + h * 0.94),
                        connectionstyle="arc3,rad=-0.22", arrowstyle="-|>,head_length=3.2,head_width=2.0",
                        color=BLK, lw=0.65, ls="--", zorder=zorder + 1.2)
    ax.add_patch(a)


# =============================================================================
# FIGURE 1: Concise, Spacious Two-Panel IEEE TIP Motivation & Principle Figure
# =============================================================================
def build_fig_principle(assets: Dict[str, np.ndarray]) -> None:
    """Concise 3-step contrast with generous white separation between (a) and (b)."""
    fig, ax = plt.subplots(figsize=(11.2, 4.85))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Blind Iterative Refinement (IRW-GRX) — 3 concise visual stages
    # =========================================================================
    _shadow_card(ax, 0.008, 0.590, 0.984, 0.375, fc="none", lw=0.88, ls="--", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.024, 0.965, "(a) Blind Iterative Refinement (IRW-GRX): Self-Feedback Collapse",
                    fc=PAL["rose_xl"], fs=11.0, pad=0.18, zorder=7.0)

    # Stage A1: Real 3D Cube + Initial Score Map S_0 + 3D Bars
    _shadow_card(ax, 0.022, 0.642, 0.305, 0.285, title="1. Initial Scores $S_0$ (Mixed Upper Tail)", accent=PAL["blue_xl"], title_fs=10.4, hdr_h=0.048)
    _draw_real_3d_hsi_cube(ax, 0.036, 0.700, 0.084, 0.165, assets["rgb"], label_dims=True, fs=8.4, zorder=4.2)
    _draw_real_map_card(ax, 0.132, 0.706, 0.072, 0.145, assets["s0"], CMAP_SCORE, caption="GRX $S_0$", fs=8.5)
    _draw_3d_bar_prisms(
        ax, 0.218, 0.706, 0.096, 0.152,
        [0.74, 0.80, 0.18],
        [(PAL["teal_m"], PAL["teal_l"], PAL["teal_d"]),
         (PAL["rose_m"], PAL["rose_l"], PAL["rose_d"]),
         (PAL["blue_m"], PAL["blue_l"], PAL["blue_d"])],
        ["Tgt", "Roof", "BG"], fs=8.5,
    )

    # Stage A2: Blind Tail Cutoff
    _shadow_card(ax, 0.365, 0.642, 0.238, 0.285, title="2. Blind Score-Only Cutoff", accent=PAL["rose_xl"], title_fs=10.4, hdr_h=0.048)
    tx = np.linspace(0, 1, 50)
    ty = np.exp(-3.2 * tx) * (0.2 + 2.8 * tx)
    ty = ty / ty.max()
    gx, gy, gw, gh = 0.386, 0.746, 0.196, 0.112
    ax.add_patch(Rectangle((gx, gy), gw, gh, facecolor="#FFFFFF", edgecolor=BLK, lw=0.68, zorder=4))
    xs = gx + (0.04 + 0.92 * tx) * gw
    ys = gy + (0.10 + 0.78 * ty) * gh
    ax.fill_between(xs, gy + 0.10 * gh, ys, where=(tx < 0.66), color=PAL["blue_l"], alpha=0.85, zorder=4.1)
    ax.fill_between(xs, gy + 0.10 * gh, ys, where=(tx >= 0.66), color=PAL["rose_d"], alpha=0.82, zorder=4.2)
    ax.plot(xs, ys, color=BLK, lw=0.95, zorder=4.4)
    ax.plot([gx + 0.65 * gw, gx + 0.65 * gw], [gy + 0.06 * gh, gy + 0.92 * gh], color=PAL["rose_dd"], lw=0.88, ls="--", zorder=4.5)
    ax.text(gx + 0.81 * gw, gy + 0.68 * gh, "Top 1%", ha="center", va="center", fontsize=8.6, fontweight="bold", color=PAL["rose_dd"], zorder=4.8)
    ax.text(0.484, 0.688, "Penalizes both: $w_{\\mathrm{Tgt}}\\downarrow$ & $w_{\\mathrm{Roof}}\\downarrow$",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=BLK, zorder=5)

    # Stage A3: Self-Amplification & Collapse
    _shadow_card(ax, 0.642, 0.642, 0.334, 0.285, title="3. Prop. 1 Amplification & Collapse", accent=PAL["rose_xl"], title_fs=10.4, hdr_h=0.048)
    _draw_3d_bar_prisms(
        ax, 0.656, 0.706, 0.106, 0.148,
        [0.34, 0.98, 0.07],
        [(PAL["teal_m"], PAL["teal_l"], PAL["teal_d"]),
         (PAL["rose_d"], PAL["rose_m"], PAL["rose_dd"]),
         (PAL["blue_m"], PAL["blue_l"], PAL["blue_d"])],
        ["Tgt", "Roof!", "BG"], fs=8.5, alert_idx=1, alert_txt="2.7–7.5×↑",
    )
    _draw_real_map_card(ax, 0.778, 0.706, 0.072, 0.145, assets["s_irw"], CMAP_SCORE, caption="IRW-GRX", fs=8.4)
    _draw_mini_roc(ax, 0.864, 0.752, 0.098, 0.100)
    ax.text(0.913, 0.696, "12/15 degraded\nWorst: $-0.343$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=PAL["rose_dd"], linespacing=1.18, zorder=5)

    _arr(ax, (0.327, 0.782), (0.365, 0.782))
    _arr(ax, (0.603, 0.782), (0.642, 0.782))
    _arr(ax, (0.760, 0.642), (0.484, 0.642), rad=-0.14, ls="--", color=PAL["rose_dd"],
         label="Unchecked Positive Feedback ($\\partial s_i / \\partial \\log w_i \\leq 0$)", lpos=(0.622, 0.606), fs=9.2)

    # =========================================================================
    # GENEROUS WHITE SEPARATION GAP (y = 0.490 .. 0.590) -> unmistakable split!
    # =========================================================================

    # =========================================================================
    # PANEL (b): Proposed PSR-Agent — 3 concise visual stages
    # =========================================================================
    _shadow_card(ax, 0.008, 0.020, 0.984, 0.458, fc="none", lw=0.92, ls="-", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.024, 0.478, "(b) Proposed PSR-Agent: Physics-Guided Adaptive & Safeguarded Loop",
                    fc=PAL["teal_xl"], fs=11.0, pad=0.18, zorder=7.0)

    # Stage B1: Multi-Scale Propose + Material vs Gain Evidence
    _shadow_card(ax, 0.022, 0.125, 0.305, 0.308, title="1. Multi-Scale Proposal & Physical Evidence", accent=PAL["blue_xl"], title_fs=10.2, hdr_h=0.048)
    _draw_3d_feature_pyramid(ax, 0.032, 0.196, 0.080, 0.168)
    _draw_mini_spectrum(ax, 0.126, 0.218, 0.088, 0.140, is_target=True)
    _draw_mini_spectrum(ax, 0.226, 0.218, 0.088, 0.140, is_target=False)
    ax.text(0.170, 0.188, "Material ($E^{\\mathrm{mat}}\\uparrow$)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PAL["teal_dd"], zorder=5)
    ax.text(0.270, 0.188, "Gain-only ($\\eta\\downarrow$)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PAL["rose_dd"], zorder=5)
    ax.text(0.174, 0.148, "Rank-tail $R_1\\dots R_{N_c}$ · 3 BG Rings · 2D FFT · Aux. CRD", ha="center", va="center", fontsize=8.5, color=BLK, zorder=5)

    # Stage B2: Online Adaptive Policy + 4-Layer Safeguard Gate
    _shadow_card(ax, 0.362, 0.125, 0.328, 0.308, title="2. Online Policy $\\pi_{\\theta,\\lambda}$ & Safeguard Gate", accent=PAL["lav_xl"], title_fs=10.2, hdr_h=0.048)
    _draw_3d_llm_prism(ax, 0.376, 0.236, 0.096, 0.130, title="", zorder=4.2)
    chips = [
        (0.328, PAL["teal_l"], "TGT $w\\downarrow$"),
        (0.282, PAL["blue_l"], "BG  $w\\uparrow$"),
        (0.236, PAL["sand_l"], "ART $=1$"),
    ]
    for cy_c, fc_c, txt_c in chips:
        ax.add_patch(FancyBboxPatch((0.482, cy_c), 0.062, 0.036, boxstyle="round,pad=0.0,rounding_size=0.005",
                                    facecolor=fc_c, edgecolor=BLK, lw=0.62, zorder=4.6))
        ax.text(0.513, cy_c + 0.018, txt_c, ha="center", va="center", fontsize=7.9, fontweight="bold", color=BLK, zorder=5.0)
    _draw_mini_gauge(ax, 0.594, 0.278, ry=0.064, val_frac=0.56, label="$\\delta_A \\leq 0.25$", fs=8.2)
    _draw_3d_shield(ax, 0.656, 0.304, ry=0.048, fc_l=PAL["teal_l"], fc_r=PAL["teal_m"], check=True)
    ax.text(0.656, 0.236, "Rollback", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    # Compact probe + feedback bar inside bottom of Stage B2
    ax.add_patch(FancyBboxPatch((0.376, 0.142), 0.300, 0.056, boxstyle="round,pad=0.0,rounding_size=0.006",
                                facecolor=PAL["lav_xl"], edgecolor=BLK, lw=0.62, zorder=4.2))
    _draw_probe_pulse(ax, 0.386, 0.150, 0.048, 0.040, zorder=4.5)
    ax.text(0.556, 0.170, "Probe & Shadow Feedback $\\to$ OMD $(\\theta_t, \\lambda_t)$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BLK, zorder=5)

    # Stage B3: Certified Purified Output
    _shadow_card(ax, 0.725, 0.125, 0.251, 0.308, title="3. Certified Purified Output", accent=PAL["teal_xl"], title_fs=10.2, hdr_h=0.048)
    _draw_real_map_card(ax, 0.742, 0.220, 0.082, 0.150, assets["s_psr"], CMAP_SCORE, caption="PSR Map", fs=8.5)
    _draw_3d_bar_prisms(
        ax, 0.844, 0.220, 0.114, 0.154,
        [0.94, 0.20, 0.07],
        [(PAL["teal_d"], PAL["teal_m"], PAL["teal_dd"]),
         (PAL["rose_l"], PAL["rose_xl"], PAL["rose_m"]),
         (PAL["blue_l"], PAL["blue_xl"], PAL["blue_m"])],
        ["Tgt", "Roof", "BG"], fs=8.5,
    )
    ax.text(0.850, 0.152, "Prop. 2: $\\geq 90\\%$ $\\mathrm{pAUC}_\\beta$ ($149\\times$ safer)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAL["teal_dd"], zorder=5)

    _arr(ax, (0.327, 0.280), (0.362, 0.280))
    _arr(ax, (0.690, 0.280), (0.725, 0.280))

    # Clean bottom outer feedback loop
    ax.plot([0.594, 0.594, 0.174], [0.125, 0.056, 0.056], color=BLK, lw=0.95, zorder=4)
    _arr(ax, (0.174, 0.056), (0.174, 0.125), lw=0.95)
    ax.text(
        0.384, 0.056,
        "Accepted Outer Loop ($t = 1\\dots T_{\\max}$): Feed Purified $(w_{t+1}, S_{t+1})$",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLK,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=BLK, lw=0.72), zorder=6.5,
    )

    fig.tight_layout(pad=0.10)
    fig.savefig(FIG_DIR / "fig_principle.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_principle.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURE 2: Refined Nature / IEEE TIP Technical System Architecture Blueprint
# =============================================================================
def _ortho_arrow(
    ax, pts: list[Tuple[float, float]], lw: float = 0.80, ls: str = "-",
    color: str = BLK, head: Tuple[float, float] = (4.2, 2.4), zorder: float = 5.5,
) -> None:
    """Draw a crisp orthogonal polyline ending in a refined filled arrowhead."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) >= 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_joinstyle="round", solid_capstyle="round", zorder=zorder)
        a = FancyArrowPatch(
            pts[-2], pts[-1],
            arrowstyle=f"-|>,head_length={head[0]},head_width={head[1]}",
            color=color, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(a)


def _draw_fine_hsi_cube(
    ax, x: float, y: float, w: float, h: float, rgb_img: np.ndarray,
    fs: float = 8.4, zorder: float = 4.2,
) -> None:
    """Delicate 16-slice isometric HSI cube with harmonious muted mineral-spectral gradient."""
    fw, fh = w * 0.60, h * 0.68
    dx, dy = w * 0.36, h * 0.28
    asp = _fig_aspect(ax)

    # Soft ground shadow
    sh = [(x + 0.004, y - 0.005), (x + fw + 0.004, y - 0.005),
          (x + fw + dx + 0.004, y + dy - 0.005), (x + dx + 0.004, y + dy - 0.005)]
    ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.07, zorder=zorder - 0.3))

    # Smooth 16-band refined spectral gradient (muted steel-blue -> sage -> pale ochre -> dusty rose)
    spec_cmap = LinearSegmentedColormap.from_list(
        "refined_spec",
        ["#89AACB", "#8EB8C9", "#94C3BE", "#A3CBB3", "#C5D4A8", "#DFCE9E", "#DEB298", "#D29B96"],
    )
    n_sl = 16
    for k in range(n_sl):
        f0, f1 = k / n_sl, (k + 1) / n_sl
        col = spec_cmap((k + 0.5) / n_sl)
        ox0, oy0, ox1, oy1 = dx * f0, dy * f0, dx * f1, dy * f1
        top_sl = [(x + ox0, y + fh + oy0), (x + fw + ox0, y + fh + oy0),
                  (x + fw + ox1, y + fh + oy1), (x + ox1, y + fh + oy1)]
        side_sl = [(x + fw + ox0, y + oy0), (x + fw + ox1, y + oy1),
                   (x + fw + ox1, y + fh + oy1), (x + fw + ox0, y + fh + oy0)]
        ax.add_patch(Polygon(top_sl, closed=True, facecolor=col, edgecolor="none", alpha=0.62, zorder=zorder))
        ax.add_patch(Polygon(side_sl, closed=True, facecolor=col, edgecolor="none", alpha=0.86, zorder=zorder))
        if k in (4, 8, 12):
            ax.plot([x + ox0, x + fw + ox0], [y + fh + oy0, y + fh + oy0], color="#334155", lw=0.28, alpha=0.40, zorder=zorder + 0.15)
            ax.plot([x + fw + ox0, x + fw + ox0], [y + oy0, y + fh + oy0], color="#334155", lw=0.28, alpha=0.40, zorder=zorder + 0.15)

    top_all = [(x, y + fh), (x + fw, y + fh), (x + fw + dx, y + fh + dy), (x + dx, y + fh + dy)]
    side_all = [(x + fw, y), (x + fw + dx, y + dy), (x + fw + dx, y + fh + dy), (x + fw, y + fh)]
    ax.add_patch(Polygon(top_all, closed=True, facecolor="none", edgecolor=BLK, lw=0.62, zorder=zorder + 0.25))
    ax.add_patch(Polygon(side_all, closed=True, facecolor="none", edgecolor=BLK, lw=0.62, zorder=zorder + 0.25))
    ax.imshow(rgb_img, extent=(x, x + fw, y, y + fh), aspect="auto", interpolation="bilinear", zorder=zorder + 0.2)
    ax.add_patch(Rectangle((x, y), fw, fh, facecolor="none", edgecolor=BLK, lw=0.68, zorder=zorder + 0.35))

    # Crisp thin target reticle
    tx, ty = x + fw * 0.45, y + fh * 0.49
    ry_c = fh * 0.14
    rx_c = ry_c / asp
    ax.add_patch(Ellipse((tx, ty), rx_c * 2, ry_c * 2, facecolor="none", edgecolor="#FFFFFF", lw=0.95, zorder=zorder + 0.4))
    ax.add_patch(Ellipse((tx, ty), rx_c * 2, ry_c * 2, facecolor="none", edgecolor="#A64444", lw=0.58, ls="--", zorder=zorder + 0.45))

    ax.text(x + fw * 0.5, y - h * 0.08, "$W$", ha="center", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)
    ax.text(x - w * 0.06, y + fh * 0.5, "$H$", ha="right", va="center", fontsize=fs, color=BLK, zorder=zorder + 1)
    ax.text(x + fw + dx * 0.65, y + dy * 0.18, "$B$", ha="left", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)


def _draw_fine_pyramid(ax, x: float, y: float, w: float, h: float, zorder: float = 4.2) -> None:
    """Delicate 4-layer isometric multi-scale rank-tail pyramid in unified steel-blue tones."""
    fills = ["#E8F0F8", "#D4E3F2", "#BBD3E9", "#9BBEE0"]
    cx = x + w * 0.50
    peaks = []
    for k in range(4):
        sc = 1.0 - 0.15 * k
        pw, sk, ph = w * 0.72 * sc, w * 0.25 * sc, h * 0.21 * sc
        by = y + k * (h * 0.235)
        sh = [(cx - pw / 2 - sk * 0.4 + 0.003, by - 0.004), (cx + pw / 2 - sk * 0.4 + 0.003, by - 0.004),
              (cx + pw / 2 + sk * 0.6 + 0.003, by + ph - 0.004), (cx - pw / 2 + sk * 0.6 + 0.003, by + ph - 0.004)]
        ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.06, zorder=zorder + k * 0.3 - 0.1))
        poly = [(cx - pw / 2 - sk * 0.4, by), (cx + pw / 2 - sk * 0.4, by),
                (cx + pw / 2 + sk * 0.6, by + ph), (cx - pw / 2 + sk * 0.6, by + ph)]
        ax.add_patch(Polygon(poly, closed=True, facecolor=fills[k], edgecolor=BLK, lw=0.58, alpha=0.95, zorder=zorder + k * 0.3))
        px, py = cx + sk * 0.08, by + ph * 0.50
        peaks.append((px, py))
        ax.add_patch(Ellipse((px, py), pw * 0.36, ph * 0.48, facecolor="#E6C9C9", edgecolor="#7F3939", lw=0.38, alpha=0.75, zorder=zorder + k * 0.3 + 0.08))
        ax.add_patch(Ellipse((px, py), pw * 0.15, ph * 0.21, facecolor="#B86B6B", edgecolor=BLK, lw=0.40, zorder=zorder + k * 0.3 + 0.12))
    ax.plot([p[0] for p in peaks], [p[1] for p in peaks], color="#334155", lw=0.52, ls=":", zorder=zorder + 1.8)


def _draw_fine_json_doc(ax, x: float, y: float, w: float, h: float, zorder: float = 4.5) -> None:
    """Crisp folded-corner document icon with fine padlock badge for Anonymous JSON Packet."""
    fold = min(w, h) * 0.24
    sh = [(x + 0.003, y - 0.004), (x + w + 0.003, y - 0.004),
          (x + w + 0.003, y + h - fold - 0.004), (x + w - fold + 0.003, y + h - 0.004), (x + 0.003, y + h - 0.004)]
    ax.add_patch(Polygon(sh, closed=True, facecolor=SHADOW_COL, edgecolor="none", alpha=0.07, zorder=zorder - 0.2))
    doc = [(x, y), (x + w, y), (x + w, y + h - fold), (x + w - fold, y + h), (x, y + h)]
    ax.add_patch(Polygon(doc, closed=True, facecolor="#F8F9FC", edgecolor=BLK, lw=0.62, zorder=zorder))
    ear = [(x + w - fold, y + h), (x + w - fold, y + h - fold), (x + w, y + h - fold)]
    ax.add_patch(Polygon(ear, closed=True, facecolor="#E2E5F3", edgecolor=BLK, lw=0.52, zorder=zorder + 0.1))
    # Subtle JSON braces & lines
    ax.text(x + w * 0.44, y + h * 0.64, "{ }", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#4A548A", zorder=zorder + 0.2)
    for k, frac in enumerate([0.40, 0.26, 0.14]):
        lw_line = 0.68 if k != 1 else 0.50
        ax.plot([x + w * 0.16, x + w * (0.16 + lw_line)], [y + h * frac, y + h * frac],
                color="#64748B", lw=0.65, solid_capstyle="round", zorder=zorder + 0.2)
    # Mini padlock at bottom-right corner
    _draw_padlock(ax, x + w * 0.88, y + h * 0.18, ry=h * 0.22, zorder=zorder + 0.5)


def _draw_fine_detector_suite(ax, x: float, y: float, w: float, h: float, zorder: float = 4.2) -> None:
    """Harmonious sage-teal & steel-blue 3D encoder-decoder prism suite with smooth skip arc."""
    specs = [
        (0.00, 0.14, 0.92, "#D8EBE4", "#EFF7F4", "#7FB4A1"),
        (0.20, 0.12, 0.70, "#DDE9F4", "#F2F7FB", "#8BB0D0"),
        (0.39, 0.12, 0.46, "#E2E5F3", "#F4F5FA", "#959EC9"),
        (0.58, 0.12, 0.70, "#DDE9F4", "#F2F7FB", "#8BB0D0"),
        (0.77, 0.14, 0.92, "#D8EBE4", "#EFF7F4", "#7FB4A1"),
    ]
    dx, dy = w * 0.085, h * 0.14
    for xf, wf, hf, c1, c2, c3 in specs:
        fh = h * 0.76 * hf
        sy = y + (h * 0.76 - fh) / 2
        _draw_3d_prism(ax, x + w * xf, sy, w * wf, fh, dx, dy, c1, c2, c3, lw=0.56, shadow=True, zorder=zorder + xf)
    a = FancyArrowPatch((x + w * 0.09, y + h * 0.92), (x + w * 0.87, y + h * 0.92),
                        connectionstyle="arc3,rad=-0.20", arrowstyle="-|>,head_length=3.0,head_width=1.8",
                        color="#334155", lw=0.58, ls="--", zorder=zorder + 1.2)
    ax.add_patch(a)


def _draw_fine_vault(
    ax, x: float, y: float, w: float, h: float, label: str = "SHA-256", fs: float = 7.9, zorder: float = 4.4,
) -> None:
    """Ultra-smooth 24-strip metallic slate-indigo cylinder matching Module II palette."""
    eh = h * 0.24
    cx, yb, yt = x + w / 2, y + eh / 2, y + h - eh / 2
    ax.add_patch(Ellipse((cx + 0.0028, yb - 0.004), w * 1.04, eh * 1.06,
                         facecolor=SHADOW_COL, edgecolor="none", alpha=0.08, zorder=zorder - 0.2))
    th_bot = np.linspace(np.pi, 2 * np.pi, 48)
    bot_pts = [(cx + (w / 2) * np.cos(t), yb + (eh / 2) * np.sin(t)) for t in th_bot]
    body_poly = Polygon([(x, yt)] + bot_pts + [(x + w, yt)], closed=True, facecolor="none", edgecolor="none")
    ax.add_patch(body_poly)

    cyl_cmap = LinearSegmentedColormap.from_list(
        "indigo_cyl", ["#8C95BE", "#B7BEE0", "#E7EAF7", "#FAFBFD", "#DCE0F3", "#A9B2D6", "#7E88B4"],
    )
    n_s = 24
    sw = w / n_s
    for i in range(n_s):
        sc = cyl_cmap(i / (n_s - 1))
        r_s = Rectangle((x + i * sw, y), sw + 0.0005, h, facecolor=sc, edgecolor="none", zorder=zorder + 0.1)
        r_s.set_clip_path(body_poly)
        ax.add_patch(r_s)

    for frac in [0.36, 0.68]:
        ay = yb + (yt - yb) * frac
        ax.add_patch(Arc((cx, ay), w, eh * 0.68, theta1=180, theta2=360, edgecolor="#334155", lw=0.34, alpha=0.45, zorder=zorder + 0.25))
    ax.add_patch(Arc((cx, yb), w, eh, theta1=180, theta2=360, edgecolor=BLK, lw=0.66, zorder=zorder + 0.35))
    ax.plot([x, x], [yb, yt], color=BLK, lw=0.66, zorder=zorder + 0.35)
    ax.plot([x + w, x + w], [yb, yt], color=BLK, lw=0.66, zorder=zorder + 0.35)
    ax.add_patch(Ellipse((cx, yt), w, eh, facecolor="#EEF0FA", edgecolor=BLK, lw=0.66, zorder=zorder + 0.40))
    ax.add_patch(Ellipse((cx, yt), w * 0.60, eh * 0.50, facecolor="none", edgecolor="#4A548A", lw=0.38, alpha=0.45, zorder=zorder + 0.45))
    ax.text(cx, y + h * 0.40, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=BLK, zorder=zorder + 0.8)


def build_fig_architecture(assets: Dict[str, np.ndarray]) -> None:
    """Spacious, aligned 3x3 IEEE TIP architecture with harmonious cool mineral palette & fine vector art."""
    fig, ax = plt.subplots(figsize=(12.4, 6.20))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Harmonious 3-column architectural palette (Steel-Blue -> Slate-Indigo -> Sage-Teal)
    C1_HDR, C1_LT, C1_MID, C1_DK = "#EEF4FA", "#DCE8F4", "#8DB1D2", "#345E86"
    C2_HDR, C2_LT, C2_MID, C2_DK = "#F1F2FA", "#E1E4F4", "#98A0CC", "#485186"
    C3_HDR, C3_LT, C3_MID, C3_DK = "#EDF6F3", "#D7EBE4", "#7BB3A0", "#266855"
    C_OFF_HDR, C_FIRE = "#F5F7FA", "#A84A46"

    # Strict 3-column geometry with generous breathing gaps (0.044 between modules!)
    # Col 1: [0.008 .. 0.304] (w=0.296, cx=0.156)
    # Col 2: [0.352 .. 0.648] (w=0.296, cx=0.500)
    # Col 3: [0.696 .. 0.992] (w=0.296, cx=0.844)
    col_x = [0.008, 0.352, 0.696]
    col_w = 0.296
    card_pad = 0.015
    cw = col_w - 2 * card_pad  # 0.266
    cx_list = [x + col_w / 2 for x in col_x]

    # Outer transparent module frames (pure white interior, delicate thin dashed border)
    mod_meta = [
        (col_x[0], cx_list[0], "Module I: Proposal & Evidence Bridge", C1_HDR),
        (col_x[1], cx_list[1], "Module II: Adaptive Policy & Reasoning", C2_HDR),
        (col_x[2], cx_list[2], "Module III: Safeguarded Update", C3_HDR),
    ]
    for mx, mcx, mtitle, mfc in mod_meta:
        _shadow_card(ax, mx, 0.242, col_w, 0.728, fc="none", lw=0.72, ls="--", r=0.013, shadow=False, zorder=1.0)
        _floating_badge(ax, mcx, 0.970, mtitle, fc=mfc, fs=10.6, pad=0.20, lw=0.68, ha="center", zorder=7.0)

    # Strict 3-row horizontal alignment across ALL three columns!
    # Row 1: y=0.736..0.922 (h=0.186)
    # Row 2: y=0.504..0.690 (h=0.186)
    # Row 3: y=0.268..0.458 (h=0.190)
    r1_y, r1_h = 0.736, 0.186
    r2_y, r2_h = 0.504, 0.186
    r3_y, r3_h = 0.268, 0.190

    # =========================================================================
    # MODULE I (Steel-Blue family)
    # =========================================================================
    x1 = col_x[0] + card_pad

    # M1-R1: Hyperspectral Input & Separated Views
    _shadow_card(ax, x1, r1_y, cw, r1_h, title="Hyperspectral Input & Views", accent=C1_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_fine_hsi_cube(ax, x1 + 0.018, r1_y + 0.024, 0.088, 0.112, assets["rgb"], fs=8.2, zorder=4.2)
    view_items = [
        (r1_y + 0.106, C1_LT, "$X_{\\mathrm{native}}$ (signed)"),
        (r1_y + 0.064, C1_HDR, "$X_{\\mathrm{robust}}$ (Med/MAD)"),
        (r1_y + 0.022, "#F7F9FC", "$X_{\\mathrm{net}}$ ($[0,1]$ deep)"),
    ]
    for vy, vfc, vtxt in view_items:
        ax.add_patch(FancyBboxPatch((x1 + 0.122, vy), 0.130, 0.030, boxstyle="round,pad=0.0,rounding_size=0.005",
                                    facecolor=vfc, edgecolor="#64748B", lw=0.45, zorder=4.3))
        ax.text(x1 + 0.187, vy + 0.015, vtxt, ha="center", va="center", fontsize=8.4, color=BLK, zorder=5)

    # M1-R2: Multi-Scale Rank-Tail Proposer
    _shadow_card(ax, x1, r2_y, cw, r2_h, title="Multi-Scale Rank-Tail Proposer", accent=C1_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_fine_pyramid(ax, x1 + 0.010, r2_y + 0.014, 0.098, 0.122, zorder=4.2)
    ax.text(x1 + 0.184, r2_y + 0.076,
            "4 scales $\\sigma\\in\\{0,0.8,1.6,3.2\\}$\nHysteresis + Watershed\n25% secondary exploration",
            ha="center", va="center", fontsize=8.7, color=BLK, linespacing=1.36, zorder=5)

    # M1-R3: Metadata-Aware Spectral-Spatial Evidence
    _shadow_card(ax, x1, r3_y, cw, r3_h, title="Metadata-Aware Evidence", accent=C1_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_3d_radar_rings(ax, x1 + 0.048, r3_y + 0.098, ry=0.038, tilt=0.72, zorder=4.2)
    _draw_mini_spectrum(ax, x1 + 0.098, r3_y + 0.060, 0.072, 0.076, is_target=True, zorder=4.2)
    _draw_real_map_card(ax, x1 + 0.188, r3_y + 0.060, 0.058, 0.076, assets["fft"], CMAP_SCORE, zorder=4.2)
    ax.text(x1 + 0.048, r3_y + 0.041, "3 Rings", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    ax.text(x1 + 0.134, r3_y + 0.041, "Mat / Gain", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    ax.text(x1 + 0.217, r3_y + 0.041, "2D FFT", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    ax.text(x1 + cw / 2, r3_y + 0.016, "Core-excluded rings · 8-sector edge · Aux. CRD",
            ha="center", va="center", fontsize=8.0, color="#334155", zorder=5)

    _arr(ax, (cx_list[0], r1_y), (cx_list[0], r2_y + r2_h), lw=0.78, head=(4.0, 2.3))
    _arr(ax, (cx_list[0], r2_y), (cx_list[0], r3_y + r3_h), lw=0.78, head=(4.0, 2.3))

    # =========================================================================
    # MODULE II (Slate-Indigo family)
    # =========================================================================
    x2 = col_x[1] + card_pad

    # M2-R1: Anonymous JSON Evidence Packet
    _shadow_card(ax, x2, r1_y, cw, r1_h, title="Anonymous JSON Packet", accent=C2_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_fine_json_doc(ax, x2 + 0.020, r1_y + 0.028, 0.056, 0.094, zorder=4.4)
    ax.text(x2 + 0.168, r1_y + 0.076,
            "GT-free · Zero scene names\nRegions $[\\mathrm{R001}\\dots\\mathrm{R016}]$\nContent hash SHA-256",
            ha="center", va="center", fontsize=8.7, color=BLK, linespacing=1.36, zorder=5)

    # M2-R2: Dual Engines & Online Policy Adaptation
    _shadow_card(ax, x2, r2_y, cw, r2_h, title="Engines & Online Policy $\\pi_{\\theta,\\lambda}$", accent=C2_HDR, lw=0.68, r=0.010, title_fs=9.8, hdr_h=0.038)
    _draw_3d_physics_block(ax, x2 + 0.018, r2_y + 0.075, 0.086, 0.056, title="Engine D (Phys.)", title_pos="top", fs=8.1, zorder=4.3)
    _draw_3d_llm_prism(ax, x2 + 0.142, r2_y + 0.075, 0.096, 0.056, title="Engine E (LLM)", title_pos="top", fs=8.1, zorder=4.3)
    # Clean probe/OMD strip at bottom of M2-R2
    ax.add_patch(FancyBboxPatch((x2 + 0.014, r2_y + 0.010), cw - 0.028, 0.036, boxstyle="round,pad=0.0,rounding_size=0.005",
                                facecolor=C2_HDR, edgecolor="#64748B", lw=0.48, zorder=4.2))
    _draw_probe_pulse(ax, x2 + 0.022, r2_y + 0.015, 0.044, 0.026, zorder=4.5)
    ax.text(x2 + 0.158, r2_y + 0.028, "PROBE_BG $\\to$ OMD $(\\theta_t,\\lambda_t)$",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=BLK, zorder=5)
    # Crisp bidirectional micro-arrows with visible stems between Engine E and Probe bar
    _arr(ax, (x2 + 0.178, r2_y + 0.072), (x2 + 0.178, r2_y + 0.047), lw=0.72, color=C2_DK, head=(3.0, 1.8))
    _arr(ax, (x2 + 0.204, r2_y + 0.047), (x2 + 0.204, r2_y + 0.072), lw=0.72, color=C2_DK, head=(3.0, 1.8))

    # M2-R3: Anti-Hallucination Guard & Cache
    _shadow_card(ax, x2, r3_y, cw, r3_h, title="Validator & Replay Cache", accent=C2_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_3d_shield(ax, x2 + 0.032, r3_y + 0.088, ry=0.033, fc_l=C2_LT, fc_r=C2_MID, check=True, zorder=4.6)
    ax.text(x2 + 0.032, r3_y + 0.036, "Schema\nGuard", ha="center", va="center", fontsize=7.9, fontweight="bold", color=BLK, linespacing=1.08, zorder=5)
    _arr(ax, (x2 + 0.056, r3_y + 0.082), (x2 + 0.079, r3_y + 0.082), lw=0.68, head=(3.2, 1.9))
    _draw_fine_vault(ax, x2 + 0.084, r3_y + 0.026, 0.062, 0.104, label="SHA-256", fs=7.8, zorder=4.4)
    ax.text(x2 + 0.204, r3_y + 0.076,
            "Verify packet hash\nBad ref $\\to$ ABSTAIN\n0-API replay_strict",
            ha="center", va="center", fontsize=8.4, color=BLK, linespacing=1.34, zorder=5)

    _arr(ax, (cx_list[1], r1_y), (cx_list[1], r2_y + r2_h), lw=0.78, head=(4.0, 2.3))
    _arr(ax, (cx_list[1], r2_y), (cx_list[1], r3_y + r3_h), lw=0.78, head=(4.0, 2.3))

    # =========================================================================
    # MODULE III (Sage-Teal family)
    # =========================================================================
    x3 = col_x[2] + card_pad

    # M3-R1: Budgeted Weight Controller
    _shadow_card(ax, x3, r1_y, cw, r1_h, title="Budgeted Weight Controller", accent=C3_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_real_map_card(ax, x3 + 0.016, r1_y + 0.034, 0.058, 0.096, assets["w_map"], CMAP_WEIGHT, vmin=0.5, vmax=1.5, caption="$w^{(T)}$", fs=8.2, cap_dy=0.008, zorder=4.3)
    # Sleek minimal budget bars in harmonious cool mineral tones
    bars_spec = [
        (r1_y + 0.106, 0.36, C1_MID, "$M_- \\leq 0.015$"),
        (r1_y + 0.066, 0.25, C3_MID, "$M_+ \\leq 0.008$"),
        (r1_y + 0.026, 0.90, C2_MID, "$N_{\\mathrm{eff}} \\geq 0.96N$"),
    ]
    for by_b, frac_b, col_b, txt_b in bars_spec:
        ax.text(x3 + 0.088, by_b + 0.010, txt_b, ha="left", va="center", fontsize=8.4, color=BLK, zorder=5)
        bx_b, bw_b = x3 + 0.184, 0.068
        ax.add_patch(FancyBboxPatch((bx_b, by_b + 0.003), bw_b, 0.014, boxstyle="round,pad=0.0,rounding_size=0.003",
                                    facecolor="#F1F5F9", edgecolor="#64748B", lw=0.42, zorder=4.2))
        ax.add_patch(FancyBboxPatch((bx_b, by_b + 0.003), bw_b * frac_b, 0.014, boxstyle="round,pad=0.0,rounding_size=0.003",
                                    facecolor=col_b, edgecolor="none", zorder=4.3))

    # M3-R2: Pluggable Detector Refit
    _shadow_card(ax, x3, r2_y, cw, r2_h, title="Pluggable Detector Refit", accent=C3_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    _draw_fine_detector_suite(ax, x3 + 0.014, r2_y + 0.024, 0.108, 0.104, zorder=4.3)
    ax.text(x3 + 0.194, r2_y + 0.076,
            "GRX · CRD · Auto-AD\nPDBSNet · GT-HAD\nTrust-Region $\\mathcal{L}_{\\mathrm{TR}}$",
            ha="center", va="center", fontsize=8.6, color=BLK, linespacing=1.34, zorder=5)

    # M3-R3: 4-Layer Safeguard Gate & Certified Output
    _shadow_card(ax, x3, r3_y, cw, r3_h, title="4-Layer Gate & Certification", accent=C3_HDR, lw=0.68, r=0.010, title_fs=10.0, hdr_h=0.038)
    gates = [
        (r3_y + 0.114, C1_MID, C1_HDR, "G1: Drift $\\delta_A\\leq 0.25$ (Thm. 1)"),
        (r3_y + 0.082, C2_MID, C2_HDR, "G2: Utility $\\Delta J\\geq 10^{-3}$"),
        (r3_y + 0.050, C3_MID, C3_HDR, "G3: Paired $S_B \\succ S_C$"),
        (r3_y + 0.018, C3_DK,  C3_LT,  "G4: Prop. 2 Rank Proj."),
    ]
    for gy_g, bar_c, bg_c, txt_g in gates:
        ax.add_patch(FancyBboxPatch((x3 + 0.012, gy_g), 0.164, 0.025, boxstyle="round,pad=0.0,rounding_size=0.004",
                                    facecolor=bg_c, edgecolor="#94A3B8", lw=0.42, zorder=4.3))
        # Delicate colored left accent stripe
        ax.add_patch(Rectangle((x3 + 0.012, gy_g), 0.0045, 0.025, facecolor=bar_c, edgecolor="none", zorder=4.4))
        ax.text(x3 + 0.097, gy_g + 0.0125, txt_g, ha="center", va="center", fontsize=7.9, fontweight="bold", color=BLK, zorder=5)
    _draw_real_map_card(ax, x3 + 0.188, r3_y + 0.036, 0.064, 0.098, assets["s_psr"], CMAP_SCORE, caption="Certified $S^*$", fs=8.0, cap_dy=0.008, zorder=4.3)

    _arr(ax, (cx_list[2], r1_y), (cx_list[2], r2_y + r2_h), lw=0.78, head=(4.0, 2.3))
    _arr(ax, (cx_list[2], r2_y), (cx_list[2], r3_y + r3_h), lw=0.78, head=(4.0, 2.3))

    # =========================================================================
    # CLEAN ORTHOGONAL INTER-MODULE CONNECTORS (zero awkward diagonal slashes!)
    # =========================================================================
    # Mod I (Row 3 right) -> crisp Z-path in wide gap x=0.328 -> Mod II (Row 1 left)
    _ortho_arrow(ax, [(x1 + cw, r3_y + r3_h * 0.50), (0.328, r3_y + r3_h * 0.50),
                      (0.328, r1_y + r1_h * 0.50), (x2, r1_y + r1_h * 0.50)], lw=0.82)
    # Mod II (Row 3 right) -> crisp Z-path in wide gap x=0.672 -> Mod III (Row 1 left)
    _ortho_arrow(ax, [(x2 + cw, r3_y + r3_h * 0.50), (0.672, r3_y + r3_h * 0.50),
                      (0.672, r1_y + r1_h * 0.50), (x3, r1_y + r1_h * 0.50)], lw=0.82)

    # Outer Accepted Refinement Loop (cleanly joins Module III frame -> Module I frame)
    _ortho_arrow(ax, [(cx_list[2] - 0.048, 0.242), (cx_list[2] - 0.048, 0.198),
                      (cx_list[0], 0.198), (cx_list[0], 0.242)], lw=0.84, color=C3_DK)
    ax.text(
        0.476, 0.198, "Accepted Outer Iteration ($t \\leftarrow t+1$): Feed Purified $(w_{t+1}, S_{t+1})$",
        ha="center", va="center", fontsize=9.4, fontweight="bold", color=BLK,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=C3_DK, lw=0.68), zorder=6.5,
    )

    # =========================================================================
    # ZERO-LEAKAGE FIREWALL & OFFLINE EVALUATION SUITE (Clean Neutral Slate)
    # =========================================================================
    ax.plot([0.008, 0.992], [0.148, 0.148], color=C_FIRE, lw=0.90, ls="--", zorder=4)
    ax.text(
        0.500, 0.148, "Zero-Leakage Firewall  (Ground Truth Isolated Offline)",
        ha="center", va="center", fontsize=9.4, fontweight="bold", color=BLK,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FDF4F3", ec=C_FIRE, lw=0.72), zorder=6.5,
    )

    _shadow_card(ax, 0.008, 0.016, 0.984, 0.100, fc="none", lw=0.72, r=0.010, shadow=False, zorder=1.0)
    off_specs = [
        (0.024, "Offline GT & SHA-256 Manifest"),
        (0.356, "Frozen 3D-ROC & Low-FPR Suite"),
        (0.688, "Bootstrap CI & RQ4 Safety Audit"),
    ]
    for ox, otxt in off_specs:
        _shadow_card(ax, ox, 0.032, 0.288, 0.068, fc=C_OFF_HDR, lw=0.65, r=0.007, shadow=True, zorder=3.0)
        ax.text(ox + 0.164, 0.066, otxt, ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLK, zorder=5)

    _draw_real_map_card(ax, 0.038, 0.043, 0.030, 0.046, assets["gt"], "gray", zorder=4.2)
    _draw_mini_roc(ax, 0.370, 0.043, 0.034, 0.046, zorder=4.2)
    _draw_3d_shield(ax, 0.714, 0.066, ry=0.023, fc_l=C1_LT, fc_r=C1_MID, check=True, zorder=4.5)

    _arr(ax, (cx_list[2] + 0.048, r3_y), (cx_list[2] + 0.048, 0.100), lw=0.80, ls=":", head=(4.0, 2.3))
    _arr(ax, (0.312, 0.066), (0.356, 0.066), lw=0.78, head=(4.0, 2.3))
    _arr(ax, (0.644, 0.066), (0.688, 0.066), lw=0.78, head=(4.0, 2.3))

    fig.tight_layout(pad=0.10)
    fig.savefig(FIG_DIR / "fig_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_architecture.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURES 3, 4, 5: Cohesive Aspect-True Single-Column Module Schematics
# =============================================================================
def build_module_schematics() -> None:
    # --- FIG 3: MODULE I ---
    fig, ax = plt.subplots(figsize=(5.8, 2.40))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _shadow_card(ax, 0.008, 0.03, 0.984, 0.94, fc="none", lw=0.85, r=0.015, shadow=False, zorder=1)

    _shadow_card(ax, 0.028, 0.11, 0.278, 0.78, title="4-Scale Rank-Tail", accent=PAL["blue_xl"], title_fs=10.8, hdr_h=0.16)
    _draw_3d_feature_pyramid(ax, 0.056, 0.26, 0.222, 0.42, zorder=4)
    ax.text(0.167, 0.185, "$\\sigma\\in\\{0,0.8,1.6,3.2\\}$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.352, 0.11, 0.278, 0.78, title="Core & 3 BG Rings", accent=PAL["teal_xl"], title_fs=10.8, hdr_h=0.16)
    _draw_3d_radar_rings(ax, 0.491, 0.48, ry=0.185, tilt=0.72, zorder=4)
    ax.text(0.491, 0.185, "$A_r$: $(1,4],(4,8],(8,15]$", ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.676, 0.11, 0.296, 0.78, title="Material vs. Gain Fit", accent=PAL["sand_xl"], title_fs=10.8, hdr_h=0.16)
    _draw_mini_spectrum(ax, 0.706, 0.285, 0.236, 0.365, is_target=True, zorder=4)
    ax.text(0.824, 0.185, "$c\\approx g_r^* a_r+b_r^*\\mathbf{1}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=BLK, zorder=5)

    _arr(ax, (0.306, 0.50), (0.352, 0.50))
    _arr(ax, (0.630, 0.50), (0.676, 0.50))
    fig.tight_layout(pad=0.08)
    fig.savefig(FIG_DIR / "fig_mod1_bridge.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_mod1_bridge.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 4: MODULE II ---
    fig, ax = plt.subplots(figsize=(5.8, 2.40))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _shadow_card(ax, 0.008, 0.03, 0.984, 0.94, fc="none", lw=0.85, r=0.015, shadow=False, zorder=1)

    _shadow_card(ax, 0.024, 0.34, 0.192, 0.54, title="JSON Packet", accent=PAL["lav_xl"], title_fs=10.4, hdr_h=0.14)
    _draw_padlock(ax, 0.120, 0.615, ry=0.072, zorder=4.5)
    ax.text(0.120, 0.435, "Anonymous\nSHA-256", ha="center", va="center", fontsize=9.4, fontweight="bold", color=BLK, linespacing=1.12, zorder=5)

    _shadow_card(ax, 0.262, 0.46, 0.236, 0.44, title="LLM Agent (E)", accent=PAL["lav_xl"], title_fs=10.4, hdr_h=0.13)
    _draw_3d_llm_prism(ax, 0.296, 0.52, 0.168, 0.24, title="", zorder=4.2)

    _shadow_card(ax, 0.262, 0.09, 0.236, 0.25, fc=PAL["lav_xl"], lw=0.78, r=0.012, zorder=3)
    _draw_probe_pulse(ax, 0.278, 0.12, 0.068, 0.14, zorder=4.3)
    ax.text(0.420, 0.25, "PROBE_BG", ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.420, 0.145, "$w+0.25\\mathbf{1}_{C_R}$", ha="center", va="center", fontsize=9.4, color=BLK, zorder=5)

    _shadow_card(ax, 0.544, 0.34, 0.204, 0.54, title="Validator", accent=PAL["rose_xl"], title_fs=10.4, hdr_h=0.14)
    _draw_3d_shield(ax, 0.646, 0.610, ry=0.105, fc_l=PAL["rose_l"], fc_r=PAL["rose_m"], check=True, zorder=4.5)
    ax.text(0.646, 0.43, "Bad $\\to$ ABSTAIN", ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLK, zorder=5)

    _draw_3d_vault_cylinder(ax, 0.800, 0.32, 0.170, 0.56, label="SHA-256\nCache\n0-API", fs=9.6, zorder=4.3)

    _arr(ax, (0.216, 0.64), (0.262, 0.64))
    _arr(ax, (0.336, 0.46), (0.336, 0.34), color=PAL["lav_dd"], label="QUERY", lpos=(0.285, 0.40), fs=8.8)
    _arr(ax, (0.424, 0.34), (0.424, 0.46), color=PAL["lav_dd"], label="Drift", lpos=(0.472, 0.40), fs=8.8)
    _arr(ax, (0.498, 0.64), (0.544, 0.64))
    _arr(ax, (0.748, 0.60), (0.800, 0.60))
    fig.tight_layout(pad=0.08)
    fig.savefig(FIG_DIR / "fig_mod2_agent.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_mod2_agent.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 5: MODULE III ---
    fig, ax = plt.subplots(figsize=(5.8, 2.55))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _shadow_card(ax, 0.008, 0.03, 0.984, 0.94, fc="none", lw=0.85, r=0.015, shadow=False, zorder=1)

    _shadow_card(ax, 0.024, 0.21, 0.214, 0.68, title="Shadow Refit", accent=PAL["teal_xl"], title_fs=10.4, hdr_h=0.14)
    _draw_3d_detector_suite(ax, 0.054, 0.43, 0.154, 0.25, zorder=4.3)
    ax.text(0.131, 0.30, "Paired $S_C, S_B$\n$\\gamma\\in\\{.5,.25,.125\\}$", ha="center", va="center", fontsize=9.2, color=BLK, linespacing=1.18, zorder=5)

    _shadow_card(ax, 0.276, 0.21, 0.238, 0.68, title="Gates 1–3", accent=PAL["teal_xl"], title_fs=10.4, hdr_h=0.14)
    _draw_mini_gauge(ax, 0.395, 0.54, ry=0.155, val_frac=0.58, label="", zorder=4.4)
    ax.text(0.395, 0.35, "G1: $\\delta_A\\leq 0.25$\nG2: $\\Delta J\\geq 10^{-3}$\nG3: $S_B \\succ S_C$",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLK, linespacing=1.20, zorder=5)

    _shadow_card(ax, 0.552, 0.21, 0.168, 0.68, title="Decision", accent=PAL["sand_xl"], title_fs=10.4, hdr_h=0.14)
    _draw_3d_shield(ax, 0.636, 0.59, ry=0.110, fc_l=PAL["sand_l"], fc_r=PAL["sand_m"], check=True, zorder=4.4)
    ax.text(0.636, 0.35, "Pass: Accept\nFail: $\\gamma/2$\nor Rollback", ha="center", va="center", fontsize=9.0, color=BLK, linespacing=1.18, zorder=5)

    _shadow_card(ax, 0.758, 0.21, 0.218, 0.68, title="Prop. 2 Proj.", accent=PAL["blue_xl"], title_fs=10.4, hdr_h=0.14)
    for r_i, y_r in enumerate([0.60, 0.48, 0.36, 0.24]):
        ax.add_patch(FancyBboxPatch((0.778, y_r), 0.052, 0.074, boxstyle="round,pad=0.0,rounding_size=0.008",
                                    fc=PAL["blue_l"], ec=BLK, lw=0.68, zorder=4))
        ax.add_patch(FancyBboxPatch((0.904, y_r), 0.052, 0.074, boxstyle="round,pad=0.0,rounding_size=0.008",
                                    fc=PAL["teal_l"], ec=BLK, lw=0.68, zorder=4))
        ax.text(0.804, y_r + 0.037, f"$r_{r_i+1}$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=BLK, zorder=5)
        ax.text(0.930, y_r + 0.037, f"$r'_{r_i+1}$", ha="center", va="center", fontsize=9.5, fontweight="bold", color=BLK, zorder=5)
    _arr(ax, (0.832, 0.637), (0.902, 0.517), lw=0.82, head=(3.8, 2.2))
    _arr(ax, (0.832, 0.517), (0.902, 0.637), lw=0.82, head=(3.8, 2.2))
    _arr(ax, (0.832, 0.397), (0.902, 0.397), lw=0.82, head=(3.8, 2.2))
    _arr(ax, (0.832, 0.277), (0.902, 0.277), lw=0.82, head=(3.8, 2.2))
    ax.text(0.867, 0.125, "Drop $\\leq d$ (Cert.)", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PAL["teal_dd"], zorder=5)

    _arr(ax, (0.238, 0.55), (0.276, 0.55))
    _arr(ax, (0.514, 0.55), (0.552, 0.55))
    _arr(ax, (0.720, 0.55), (0.758, 0.55))
    _arr(ax, (0.636, 0.21), (0.131, 0.21), rad=-0.15, ls="--", label="Backtrack $\\gamma/2$", lpos=(0.384, 0.120), fs=9.4)

    fig.tight_layout(pad=0.08)
    fig.savefig(FIG_DIR / "fig_mod3_safeguard.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_mod3_safeguard.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    assets = _load_real_assets()
    build_fig_principle(assets)
    build_fig_architecture(assets)
    build_module_schematics()
    print("Generated all 5 polished IEEE TIP 3D schematics!")
