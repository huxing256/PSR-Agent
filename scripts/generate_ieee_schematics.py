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
# FIGURE 1: Prestigious IEEE TIP Working Principle Diagram
# =============================================================================
def build_fig_principle(assets: Dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # PANEL (a): Blind Iterative Refinement (IRW-GRX)
    _shadow_card(ax, 0.008, 0.590, 0.984, 0.388, fc="none", lw=0.88, ls="--", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.024, 0.978, "(a) Blind Iterative Refinement (IRW-GRX): Self-Feedback Collapse",
                    fc=PAL["rose_xl"], fs=11.0, pad=0.18, zorder=7.0)

    _draw_real_3d_hsi_cube(ax, 0.029, 0.708, 0.082, 0.175, assets["rgb"], label_dims=True, fs=8.8, zorder=4.0)
    ax.text(0.068, 0.656, "HSI Cube $X$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.132, 0.642, 0.192, 0.296, title="Initial Scores $S_0$", accent=PAL["blue_xl"], title_fs=10.6, hdr_h=0.048)
    _draw_real_map_card(ax, 0.143, 0.706, 0.070, 0.142, assets["s0"], CMAP_SCORE, caption="GRX $S_0$", fs=8.4)
    _draw_3d_bar_prisms(
        ax, 0.223, 0.706, 0.090, 0.155,
        [0.74, 0.80, 0.18],
        [(PAL["teal_m"], PAL["teal_l"], PAL["teal_d"]),
         (PAL["rose_m"], PAL["rose_l"], PAL["rose_d"]),
         (PAL["blue_m"], PAL["blue_l"], PAL["blue_d"])],
        ["Tgt", "Roof", "BG"], fs=8.4,
    )

    _shadow_card(ax, 0.352, 0.642, 0.168, 0.296, title="Blind Tail Cutoff", accent=PAL["rose_xl"], title_fs=10.6, hdr_h=0.048)
    tx = np.linspace(0, 1, 50)
    ty = np.exp(-3.2 * tx) * (0.2 + 2.8 * tx)
    ty = ty / ty.max()
    gx, gy, gw, gh = 0.366, 0.752, 0.140, 0.112
    ax.add_patch(Rectangle((gx, gy), gw, gh, facecolor="#FFFFFF", edgecolor=BLK, lw=0.65, zorder=4))
    xs = gx + (0.04 + 0.92 * tx) * gw
    ys = gy + (0.10 + 0.78 * ty) * gh
    ax.fill_between(xs, gy + 0.10 * gh, ys, where=(tx < 0.66), color=PAL["blue_l"], alpha=0.85, zorder=4.1)
    ax.fill_between(xs, gy + 0.10 * gh, ys, where=(tx >= 0.66), color=PAL["rose_d"], alpha=0.80, zorder=4.2)
    ax.plot(xs, ys, color=BLK, lw=0.95, zorder=4.4)
    ax.plot([gx + 0.65 * gw, gx + 0.65 * gw], [gy + 0.06 * gh, gy + 0.92 * gh], color=PAL["rose_dd"], lw=0.85, ls="--", zorder=4.5)
    ax.text(gx + 0.81 * gw, gy + 0.68 * gh, "Top 1%", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["rose_dd"], zorder=4.8)
    ax.text(0.436, 0.692, "Blindly penalizes both:\n$w_{\\mathrm{Tgt}}\\downarrow$  &  $w_{\\mathrm{Roof}}\\downarrow$",
            ha="center", va="center", fontsize=9.2, color=BLK, linespacing=1.22, zorder=5)

    _shadow_card(ax, 0.548, 0.642, 0.210, 0.296, title="Prop. 1 Self-Amplification", accent=PAL["rose_xl"], title_fs=10.6, hdr_h=0.048)
    _draw_3d_bar_prisms(
        ax, 0.558, 0.706, 0.104, 0.155,
        [0.36, 0.98, 0.07],
        [(PAL["teal_m"], PAL["teal_l"], PAL["teal_d"]),
         (PAL["rose_d"], PAL["rose_m"], PAL["rose_dd"]),
         (PAL["blue_m"], PAL["blue_l"], PAL["blue_d"])],
        ["Tgt", "Roof!", "BG"], fs=8.4, alert_idx=1, alert_txt="2.7–7.5×↑",
    )
    _draw_real_map_card(ax, 0.676, 0.706, 0.070, 0.142, assets["s_irw"], CMAP_SCORE, caption="IRW-GRX", fs=8.4)

    _shadow_card(ax, 0.786, 0.642, 0.190, 0.296, title="Low-FPR Collapse", accent=PAL["rose_xl"], title_fs=10.6, hdr_h=0.048)
    _draw_mini_roc(ax, 0.802, 0.752, 0.158, 0.118)
    ax.text(0.881, 0.692, "12/15 scenes degraded\nWorst $\\Delta\\mathrm{pAUC}_{0.01}$: $-0.343$",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, linespacing=1.22, zorder=5)

    _arr(ax, (0.112, 0.790), (0.132, 0.790))
    _arr(ax, (0.324, 0.790), (0.352, 0.790))
    _arr(ax, (0.520, 0.790), (0.548, 0.790))
    _arr(ax, (0.758, 0.790), (0.786, 0.790))
    _arr(ax, (0.653, 0.642), (0.436, 0.642), rad=-0.16, ls="--", color=PAL["rose_dd"],
         label="Unchecked Feedback ($\\partial s_i / \\partial \\log w_i \\leq 0$)", lpos=(0.545, 0.606), fs=9.2)

    # PANEL (b): Proposed PSR-Agent
    _shadow_card(ax, 0.008, 0.015, 0.984, 0.540, fc="none", lw=0.92, ls="-", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.024, 0.555, "(b) Proposed PSR-Agent: Physics-Guided Agentic Reasoning & Safeguarded Refinement",
                    fc=PAL["teal_xl"], fs=11.0, pad=0.18, zorder=7.0)

    _shadow_card(ax, 0.020, 0.220, 0.172, 0.296, title="1. Multi-Scale Propose", accent=PAL["blue_xl"], title_fs=10.4, hdr_h=0.048)
    _draw_3d_feature_pyramid(ax, 0.027, 0.282, 0.078, 0.168)
    _draw_3d_radar_rings(ax, 0.148, 0.362, ry=0.056, tilt=0.72)
    ax.text(0.106, 0.246, "Rank-tail $R_1\\dots R_K$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.212, 0.220, 0.178, 0.296, title="2. Physical Evidence", accent=PAL["teal_xl"], title_fs=10.4, hdr_h=0.048)
    _draw_mini_spectrum(ax, 0.223, 0.300, 0.072, 0.142, is_target=True)
    _draw_mini_spectrum(ax, 0.307, 0.300, 0.072, 0.142, is_target=False)
    ax.text(0.259, 0.272, "Material ($E^{\\mathrm{mat}}\\uparrow$)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PAL["teal_dd"], zorder=5)
    ax.text(0.343, 0.272, "Gain-only ($\\eta\\downarrow$)", ha="center", va="center", fontsize=8.4, fontweight="bold", color=PAL["rose_dd"], zorder=5)
    ax.text(0.301, 0.238, "Edge · 2D FFT · Aux. CRD", ha="center", va="center", fontsize=8.6, color=BLK, zorder=5)

    _shadow_card(ax, 0.410, 0.220, 0.182, 0.296, title="3. Adaptive Policy $\\pi_{\\theta,\\lambda}$", accent=PAL["lav_xl"], title_fs=10.2, hdr_h=0.048)
    _draw_3d_llm_prism(ax, 0.420, 0.312, 0.094, 0.140, title="", zorder=4.2)
    chips = [
        (0.414, PAL["teal_l"], "TGT $w\\downarrow$"),
        (0.362, PAL["blue_l"], "BG  $w\\uparrow$"),
        (0.310, PAL["sand_l"], "ART $=1$"),
    ]
    for cy_c, fc_c, txt_c in chips:
        ax.add_patch(FancyBboxPatch((0.520, cy_c), 0.064, 0.040, boxstyle="round,pad=0.0,rounding_size=0.005",
                                    facecolor=fc_c, edgecolor=BLK, lw=0.62, zorder=4.6))
        ax.text(0.552, cy_c + 0.020, txt_c, ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLK, zorder=5.0)
    ax.text(0.501, 0.248, "Primal-Dual OMD · Guard", ha="center", va="center", fontsize=8.8, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.612, 0.220, 0.172, 0.296, title="4. Safeguarded Gate", accent=PAL["sand_xl"], title_fs=10.4, hdr_h=0.048)
    _draw_mini_gauge(ax, 0.658, 0.365, ry=0.066, val_frac=0.58, label="$\\delta_A \\leq 0.25$", fs=8.3)
    _draw_3d_shield(ax, 0.742, 0.390, ry=0.052, fc_l=PAL["teal_l"], fc_r=PAL["teal_m"], check=True)
    ax.text(0.742, 0.318, "Rollback", ha="center", va="center", fontsize=8.4, fontweight="bold", color=BLK, zorder=5)
    ax.add_patch(FancyBboxPatch((0.624, 0.236), 0.148, 0.052, boxstyle="round,pad=0.0,rounding_size=0.006",
                                facecolor=PAL["teal_xl"], edgecolor=BLK, lw=0.60, zorder=4.2))
    ax.text(0.698, 0.262, "Utility $\\Delta J$ · Paired $S_B \\succ S_C$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.804, 0.220, 0.176, 0.296, title="5. Certified Output", accent=PAL["teal_xl"], title_fs=10.4, hdr_h=0.048)
    _draw_real_map_card(ax, 0.814, 0.308, 0.064, 0.136, assets["s_psr"], CMAP_SCORE, caption="PSR Map", fs=8.2)
    _draw_3d_bar_prisms(
        ax, 0.886, 0.308, 0.084, 0.142,
        [0.94, 0.20, 0.07],
        [(PAL["teal_d"], PAL["teal_m"], PAL["teal_dd"]),
         (PAL["rose_l"], PAL["rose_xl"], PAL["rose_m"]),
         (PAL["blue_l"], PAL["blue_xl"], PAL["blue_m"])],
        ["Tgt", "Roof", "BG"], fs=8.0,
    )
    ax.text(0.892, 0.244, "Prop. 2: $\\geq 90\\%$ $\\mathrm{pAUC}_\\beta$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=PAL["teal_dd"], zorder=5)

    _arr(ax, (0.192, 0.365), (0.212, 0.365))
    _arr(ax, (0.390, 0.365), (0.410, 0.365))
    _arr(ax, (0.592, 0.365), (0.612, 0.365))
    _arr(ax, (0.784, 0.365), (0.804, 0.365))

    # Widened Counterfactual Probe box so text sits comfortably with clean padding
    _shadow_card(ax, 0.326, 0.094, 0.352, 0.080, fc="#FFFFFF", lw=0.80, r=0.010, zorder=3.0)
    _draw_probe_pulse(ax, 0.338, 0.107, 0.060, 0.054, zorder=4.2)
    ax.text(0.538, 0.150, "Counterfactual Probe (PROBE_BACKGROUND)", ha="center", va="center", fontsize=9.3, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.538, 0.116, "Perturb $w + 0.25\\mathbf{1}_{C_R}$ $\\to$ measure $(\\Delta U, \\delta_A, \\delta_\\mu)$",
            ha="center", va="center", fontsize=8.8, color=BLK, zorder=5)
    _arr(ax, (0.465, 0.220), (0.465, 0.174), color=PAL["lav_dd"], label="QUERY", lpos=(0.422, 0.197), fs=8.8)
    _arr(ax, (0.538, 0.174), (0.538, 0.220), color=PAL["lav_dd"], label="Probe Telemetry", lpos=(0.604, 0.197), fs=8.8)

    ax.plot([0.698, 0.698, 0.106], [0.220, 0.048, 0.048], color=BLK, lw=0.95, zorder=4)
    _arr(ax, (0.106, 0.048), (0.106, 0.220), lw=0.95)
    ax.text(
        0.405, 0.048,
        "Accepted Outer Refinement Loop ($t = 1\\dots T_{\\max}$): Feed Purified $(w_{t+1}, S_{t+1})$",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK,
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=BLK, lw=0.72), zorder=6.5,
    )

    fig.tight_layout(pad=0.10)
    fig.savefig(FIG_DIR / "fig_principle.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_principle.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# FIGURE 2: End-to-End IEEE TIP Technical System Architecture Blueprint
# =============================================================================
def build_fig_architecture(assets: Dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _shadow_card(ax, 0.008, 0.232, 0.306, 0.742, fc="none", lw=0.88, ls="--", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.161, 0.974, "Module I: Proposal & Evidence Bridge", fc=PAL["blue_xl"], fs=10.8, pad=0.18, ha="center")

    _shadow_card(ax, 0.336, 0.232, 0.320, 0.742, fc="none", lw=0.88, ls="--", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.496, 0.974, "Module II: Adaptive Policy & Reasoning", fc=PAL["lav_xl"], fs=10.8, pad=0.18, ha="center")

    _shadow_card(ax, 0.678, 0.232, 0.314, 0.742, fc="none", lw=0.88, ls="--", r=0.012, shadow=False, zorder=1.0)
    _floating_badge(ax, 0.835, 0.974, "Module III: Safeguarded Update", fc=PAL["teal_xl"], fs=10.8, pad=0.18, ha="center")

    # --- MODULE I ---
    _shadow_card(ax, 0.022, 0.730, 0.278, 0.200, fc="#FFFFFF", lw=0.80, r=0.010)
    _draw_real_3d_hsi_cube(ax, 0.038, 0.766, 0.088, 0.132, assets["rgb"], label_dims=True, fs=8.5, zorder=4.2)
    ax.text(0.214, 0.892, "Hyperspectral Cube $X$", ha="center", va="center", fontsize=10.4, fontweight="bold", color=BLK, zorder=5)
    for k, (vc, vt) in enumerate([(PAL["blue_xl"], "Native (neg-safe)"), (PAL["teal_xl"], "Robust (Med/MAD)"), (PAL["sand_xl"], "Net $[0,1]$")]):
        vy = 0.836 - k * 0.040
        ax.add_patch(FancyBboxPatch((0.146, vy), 0.138, 0.032, boxstyle="round,pad=0.0,rounding_size=0.004",
                                    facecolor=vc, edgecolor=BLK, lw=0.55, zorder=4.4))
        ax.text(0.215, vy + 0.016, vt, ha="center", va="center", fontsize=8.4, color=BLK, zorder=5)

    _shadow_card(ax, 0.022, 0.498, 0.278, 0.186, fc="#FFFFFF", lw=0.80, r=0.010)
    _draw_3d_feature_pyramid(ax, 0.032, 0.514, 0.098, 0.150, zorder=4.2)
    ax.text(0.214, 0.642, "Multi-Scale Proposer", ha="center", va="center", fontsize=10.4, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.214, 0.562, "Rank-tail $\\sigma\\in\\{0,0.8,1.6,3.2\\}$\nHysteresis + Watershed\n+ 25% Secondary Tail",
            ha="center", va="center", fontsize=8.9, color=BLK, linespacing=1.22, zorder=5)

    _shadow_card(ax, 0.022, 0.258, 0.278, 0.198, title="Metadata-Aware Descriptor", accent=PAL["blue_xl"], title_fs=10.2, hdr_h=0.042)
    _draw_3d_radar_rings(ax, 0.068, 0.344, ry=0.046, tilt=0.72, zorder=4.2)
    _draw_mini_spectrum(ax, 0.112, 0.300, 0.072, 0.092, is_target=True, zorder=4.2)
    _draw_real_map_card(ax, 0.198, 0.300, 0.048, 0.092, assets["fft"], CMAP_SCORE, zorder=4.2)
    ax.text(0.068, 0.278, "3 Rings", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.148, 0.278, "Mat/Gain", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.222, 0.278, "2D FFT", ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.274, 0.346, "Aux.\nCRD\nEdge", ha="center", va="center", fontsize=8.4, fontweight="bold", color=BLK, linespacing=1.18, zorder=5)

    _arr(ax, (0.161, 0.730), (0.161, 0.684))
    _arr(ax, (0.161, 0.498), (0.161, 0.456))

    # --- MODULE II ---
    _shadow_card(ax, 0.352, 0.785, 0.288, 0.145, title="Anonymous JSON Evidence Packet", accent=PAL["lav_xl"], title_fs=10.2, hdr_h=0.042)
    _draw_padlock(ax, 0.378, 0.834, ry=0.024, zorder=5.0)
    ax.text(0.514, 0.834, "GT-free · No scene names · SHA-256\nRegions $[\\mathrm{R001}\\dots\\mathrm{R016}]$, Evidence $[\\mathrm{E01}\\dots\\mathrm{E14}]$",
            ha="center", va="center", fontsize=8.8, color=BLK, linespacing=1.22, zorder=5)

    # Dual 3D Engines with titles cleanly ABOVE prisms -> zero overlap with Probe arrows below!
    _shadow_card(ax, 0.352, 0.498, 0.288, 0.244, fc="#FFFFFF", lw=0.80, r=0.010)
    _draw_3d_physics_block(ax, 0.370, 0.600, 0.098, 0.112, title="Engine D (Physics)", title_pos="top", fs=8.8, zorder=4.3)
    _draw_3d_llm_prism(ax, 0.510, 0.602, 0.112, 0.112, title="Engine E (LLM)", title_pos="top", fs=8.8, zorder=4.3)

    ax.add_patch(FancyBboxPatch((0.366, 0.512), 0.260, 0.056, boxstyle="round,pad=0.0,rounding_size=0.006",
                                facecolor=PAL["lav_xl"], edgecolor=BLK, lw=0.68, zorder=4.2))
    _draw_probe_pulse(ax, 0.376, 0.520, 0.052, 0.040, zorder=4.5)
    ax.text(0.528, 0.540, "PROBE_BG $\\to$ OMD $(\\theta_t, \\lambda_t)$", ha="center", va="center", fontsize=8.6, fontweight="bold", color=BLK, zorder=5)
    # Clean bidirectional QUERY/REVIEW arrows in the clear gap between LLM prism and Probe bar
    _arr(ax, (0.548, 0.598), (0.548, 0.569), lw=0.80, color=PAL["lav_dd"], head=(3.4, 2.0))
    _arr(ax, (0.578, 0.569), (0.578, 0.598), lw=0.80, color=PAL["lav_dd"], head=(3.4, 2.0))

    _shadow_card(ax, 0.352, 0.258, 0.288, 0.198, title="Anti-Hallucination Guard & Cache", accent=PAL["lav_xl"], title_fs=10.2, hdr_h=0.042)
    _draw_3d_shield(ax, 0.386, 0.352, ry=0.040, fc_l=PAL["rose_l"], fc_r=PAL["rose_m"], check=True, zorder=4.6)
    ax.text(0.386, 0.286, "Schema\nCheck", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLK, linespacing=1.06, zorder=5)
    _arr(ax, (0.414, 0.344), (0.440, 0.344), lw=0.78, head=(3.4, 2.0))
    _draw_3d_vault_cylinder(ax, 0.446, 0.278, 0.068, 0.118, label="SHA-256", fs=8.0, zorder=4.4)
    ax.text(0.576, 0.336, "Verify packet hash\nInvalid $\\to$ ABSTAIN\n0-API replay_strict",
            ha="center", va="center", fontsize=8.7, color=BLK, linespacing=1.22, zorder=5)

    _arr(ax, (0.300, 0.355), (0.352, 0.855), rad=-0.07)
    _arr(ax, (0.420, 0.785), (0.420, 0.742))
    _arr(ax, (0.566, 0.785), (0.566, 0.742))
    _arr(ax, (0.496, 0.498), (0.496, 0.456))

    # --- MODULE III ---
    _shadow_card(ax, 0.694, 0.740, 0.282, 0.190, title="Budgeted Weight Controller", accent=PAL["teal_xl"], title_fs=10.2, hdr_h=0.042)
    # Raised slightly so w^(T) sits comfortably inside card bottom margin
    _draw_real_map_card(ax, 0.708, 0.774, 0.062, 0.106, assets["w_map"], CMAP_WEIGHT, vmin=0.5, vmax=1.5, caption="$w^{(T)}$", fs=8.2, cap_dy=0.007, zorder=4.3)
    bars_spec = [
        (0.856, 0.38, PAL["blue_d"], "$M_- \\leq 0.015$"),
        (0.816, 0.26, PAL["teal_d"], "$M_+ \\leq 0.008$"),
        (0.776, 0.92, PAL["sand_d"], "$N_{\\mathrm{eff}} \\geq 0.96N$"),
    ]
    for by_b, frac_b, col_b, txt_b in bars_spec:
        ax.text(0.784, by_b + 0.010, txt_b, ha="left", va="center", fontsize=8.4, color=BLK, zorder=5)
        bx_bar, bw_bar = 0.892, 0.072
        ax.add_patch(Rectangle((bx_bar, by_b + 0.002), bw_bar, 0.016, facecolor=PAL["slate_l"], edgecolor=BLK, lw=0.50, zorder=4.2))
        ax.add_patch(Rectangle((bx_bar, by_b + 0.002), bw_bar * frac_b, 0.016, facecolor=col_b, edgecolor="none", zorder=4.3))

    _shadow_card(ax, 0.694, 0.498, 0.282, 0.196, title="Pluggable Detector Refit", accent=PAL["teal_xl"], title_fs=10.2, hdr_h=0.042)
    _draw_3d_detector_suite(ax, 0.706, 0.520, 0.118, 0.118, zorder=4.3)
    ax.text(0.900, 0.580, "GRX · CRD · Auto-AD\nPDBSNet · GT-HAD\nTrust-Region $\\mathcal{L}_{\\mathrm{TR}}$",
            ha="center", va="center", fontsize=8.8, color=BLK, linespacing=1.24, zorder=5)

    _shadow_card(ax, 0.694, 0.258, 0.282, 0.198, title="4-Layer Gate & Thm. 1 / Prop. 2", accent=PAL["teal_xl"], title_fs=9.8, hdr_h=0.042)
    gates = [
        (0.369, PAL["blue_xl"], "G1: Drift $\\delta_A \\leq 0.25$ (Thm. 1)"),
        (0.335, PAL["teal_xl"], "G2: Utility $\\Delta J \\geq 10^{-3}$"),
        (0.301, PAL["sand_xl"], "G3: Paired $S_B \\succ S_C$"),
        (0.267, PAL["teal_l"], "G4: Prop. 2 Rank Proj."),
    ]
    for gy_g, fc_g, txt_g in gates:
        ax.add_patch(FancyBboxPatch((0.705, gy_g), 0.172, 0.028, boxstyle="round,pad=0.0,rounding_size=0.004",
                                    facecolor=fc_g, edgecolor=BLK, lw=0.55, zorder=4.3))
        ax.text(0.791, gy_g + 0.014, txt_g, ha="center", va="center", fontsize=8.1, fontweight="bold", color=BLK, zorder=5)
    # Raised slightly so Certified S* sits cleanly inside card bottom margin
    _draw_real_map_card(ax, 0.892, 0.296, 0.070, 0.106, assets["s_psr"], CMAP_SCORE, caption="Certified $S^*$", fs=8.0, cap_dy=0.008, zorder=4.3)

    _arr(ax, (0.640, 0.355), (0.694, 0.835), rad=-0.07)
    _arr(ax, (0.835, 0.740), (0.835, 0.694))
    _arr(ax, (0.835, 0.498), (0.835, 0.456))

    # Outer Loop & Firewall
    ax.plot([0.694, 0.666, 0.666, 0.161], [0.355, 0.355, 0.190, 0.190], color=BLK, lw=0.95, zorder=4)
    _arr(ax, (0.161, 0.190), (0.161, 0.258), lw=0.95)
    ax.text(
        0.415, 0.190, "Accepted Outer Iteration ($t \\leftarrow t+1$)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK,
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=BLK, lw=0.72), zorder=6.5,
    )

    ax.plot([0.008, 0.992], [0.138, 0.138], color=PAL["rose_dd"], lw=0.95, ls="--", zorder=4)
    ax.text(
        0.500, 0.138, "Zero-Leakage Firewall  (Ground Truth Strictly Isolated Offline)",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=BLK,
        bbox=dict(boxstyle="round,pad=0.15", fc=PAL["rose_xl"], ec=BLK, lw=0.75), zorder=6.5,
    )

    _shadow_card(ax, 0.008, 0.014, 0.984, 0.094, fc="none", lw=0.82, r=0.010, shadow=False, zorder=1.0)
    _shadow_card(ax, 0.024, 0.028, 0.288, 0.066, fc="#FFFFFF", lw=0.75, r=0.007, shadow=True, zorder=3.0)
    _draw_real_map_card(ax, 0.036, 0.038, 0.032, 0.046, assets["gt"], "gray", zorder=4.2)
    ax.text(0.190, 0.061, "Offline GT & SHA-256 Manifest", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.356, 0.028, 0.288, 0.066, fc="#FFFFFF", lw=0.75, r=0.007, shadow=True, zorder=3.0)
    _draw_mini_roc(ax, 0.368, 0.038, 0.036, 0.046, zorder=4.2)
    ax.text(0.522, 0.061, "Frozen 3D-ROC & Low-FPR Suite", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    _shadow_card(ax, 0.688, 0.028, 0.288, 0.066, fc="#FFFFFF", lw=0.75, r=0.007, shadow=True, zorder=3.0)
    _draw_3d_shield(ax, 0.714, 0.061, ry=0.024, fc_l=PAL["blue_l"], fc_r=PAL["blue_m"], check=True, zorder=4.5)
    ax.text(0.852, 0.061, "Bootstrap CI & RQ4 Safety Audit", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    _arr(ax, (0.835, 0.258), (0.835, 0.094), ls=":")
    _arr(ax, (0.312, 0.061), (0.356, 0.061))
    _arr(ax, (0.644, 0.061), (0.688, 0.061))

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
