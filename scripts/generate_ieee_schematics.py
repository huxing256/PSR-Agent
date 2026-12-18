"""Generate classic IEEE TGRS schematic diagrams with:
- Thin black lines (#000000, lw=0.8-0.95)
- Large black Times New Roman typography (STIX math)
- No background fill in outer large containers (pure white / transparent)
- Crisp 3D isometric illustrations for hyperspectral data cubes, multi-scale pyramids,
  detector model blocks, reasoning engines, and SHA-256 cache cylinders.

Outputs:
1. fig_principle.pdf/.png
2. fig_architecture.pdf/.png
3. fig_mod1_bridge.pdf/.png
4. fig_mod2_agent.pdf/.png
5. fig_mod3_safeguard.pdf/.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "text.color": "#000000",
    "axes.edgecolor": "#000000",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Understated pale fills ONLY for small internal graphical shapes/headers; all strokes & text are pure black
BLK = "#000000"
PAL = {
    "blue_l": "#E6EFF7",
    "blue_m": "#C8DCEE",
    "blue_d": "#8FB2D1",
    "teal_l": "#E6F2EE",
    "teal_m": "#C6E2D8",
    "teal_d": "#7DAE9D",
    "rose_l": "#F7E9E9",
    "rose_m": "#E8C7C7",
    "rose_d": "#C47D7D",
    "sand_l": "#F8F1E3",
    "sand_m": "#EBDCB9",
    "sand_d": "#C9AD74",
    "lav_l": "#EFEBF7",
    "lav_m": "#D9D0EC",
    "lav_d": "#A294C4",
    "gray_l": "#F2F4F7",
}


def _box(ax, x, y, w, h, title="", sub="", fc="#FFFFFF", hdr_fc=None,
         lw=0.85, r=0.012, title_fs=12.0, sub_fs=10.5, ls="-", zorder=2):
    """Draw a clean thin-black-bordered box with large black Times New Roman text."""
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=BLK, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    if hdr_fc and title:
        hh = min(h * 0.27, 0.068)
        hp = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=hdr_fc, edgecolor=BLK, linewidth=lw * 0.9, zorder=zorder + 0.4,
        )
        ax.add_patch(hp)
        ax.text(
            x + w / 2, y + h - hh / 2, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=BLK, zorder=zorder + 1,
        )
        if sub:
            ax.text(
                x + w / 2, y + (h - hh) / 2, sub,
                ha="center", va="center", fontsize=sub_fs, color=BLK,
                linespacing=1.18, zorder=zorder + 1,
            )
    elif title:
        if sub:
            ax.text(
                x + w / 2, y + h * 0.68, title,
                ha="center", va="center", fontsize=title_fs, fontweight="bold",
                color=BLK, zorder=zorder + 1,
            )
            ax.text(
                x + w / 2, y + h * 0.28, sub,
                ha="center", va="center", fontsize=sub_fs, color=BLK,
                linespacing=1.16, zorder=zorder + 1,
            )
        else:
            ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontsize=title_fs, fontweight="bold",
                color=BLK, zorder=zorder + 1,
            )


def _arr(ax, p1, p2, lw=0.9, rad=0.0, ls="-", label="", lpos=None, fs=10.5, zorder=5):
    """Draw a crisp thin black arrow with optional black Times New Roman label."""
    a = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=BLK, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)
    if label:
        lx, ly = lpos if lpos else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.02)
        ax.text(
            lx, ly, label, ha="center", va="center", fontsize=fs,
            color=BLK, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.95),
            zorder=zorder + 1,
        )


def _draw_3d_cube(ax, x, y, fw, fh, dx, dy, fc_front, fc_top, fc_side, lw=0.75, zorder=4):
    """Draw a single 3D isometric rectangular prism with thin black edges."""
    front = [(x, y), (x + fw, y), (x + fw, y + fh), (x, y + fh)]
    top = [(x, y + fh), (x + fw, y + fh), (x + fw + dx, y + fh + dy), (x + dx, y + fh + dy)]
    side = [(x + fw, y), (x + fw + dx, y + dy), (x + fw + dx, y + fh + dy), (x + fw, y + fh)]
    ax.add_patch(Polygon(top, closed=True, facecolor=fc_top, edgecolor=BLK, lw=lw, zorder=zorder))
    ax.add_patch(Polygon(side, closed=True, facecolor=fc_side, edgecolor=BLK, lw=lw, zorder=zorder))
    ax.add_patch(Polygon(front, closed=True, facecolor=fc_front, edgecolor=BLK, lw=lw, zorder=zorder + 0.1))


def _draw_3d_hsi_cube(ax, x, y, w, h, label_dims=True, fs=9.5, zorder=4):
    """Draw a classic 3D isometric hyperspectral data cube (H x W x B) with spectral slice lines."""
    fw, fh = w * 0.62, h * 0.68
    dx, dy = w * 0.36, h * 0.30
    _draw_3d_cube(ax, x, y, fw, fh, dx, dy, PAL["blue_l"], PAL["blue_m"], PAL["blue_d"], lw=0.75, zorder=zorder)
    # Draw subtle spectral slice lines along the depth (B bands)
    for frac in [0.25, 0.50, 0.75]:
        ox, oy = dx * frac, dy * frac
        ax.plot([x + ox, x + fw + ox], [y + fh + oy, y + fh + oy], color=BLK, lw=0.45, alpha=0.7, zorder=zorder + 0.2)
        ax.plot([x + fw + ox, x + fw + ox], [y + oy, y + fh + oy], color=BLK, lw=0.45, alpha=0.7, zorder=zorder + 0.2)
    # Mini spatial grid & anomaly highlight on front face
    for g in [0.33, 0.66]:
        ax.plot([x + fw * g, x + fw * g], [y, y + fh], color=BLK, lw=0.35, alpha=0.35, zorder=zorder + 0.2)
        ax.plot([x, x + fw], [y + fh * g, y + fh * g], color=BLK, lw=0.35, alpha=0.35, zorder=zorder + 0.2)
    ax.add_patch(Circle((x + fw * 0.56, y + fh * 0.52), min(fw, fh) * 0.14,
                        facecolor=PAL["rose_d"], edgecolor=BLK, lw=0.6, zorder=zorder + 0.3))
    if label_dims:
        ax.text(x + fw * 0.5, y - h * 0.12, "$W$", ha="center", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)
        ax.text(x - w * 0.06, y + fh * 0.5, "$H$", ha="right", va="center", fontsize=fs, color=BLK, zorder=zorder + 1)
        ax.text(x + fw + dx * 0.65, y + dy * 0.32, "$B$", ha="left", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)


def _draw_3d_pyramid(ax, x, y, w, h, zorder=4):
    """Draw 4 floating 3D isometric stacked feature planes (multi-scale rank-tail pyramid)."""
    fills = [PAL["blue_l"], PAL["blue_m"], PAL["teal_l"], PAL["teal_m"]]
    for k in range(4):
        scale = 1.0 - 0.16 * k
        pw = w * 0.72 * scale
        sk = w * 0.24 * scale
        ph = h * 0.20 * scale
        cx = x + w * 0.5
        by = y + k * (h * 0.21)
        poly = [
            (cx - pw / 2 - sk * 0.4, by),
            (cx + pw / 2 - sk * 0.4, by),
            (cx + pw / 2 + sk * 0.6, by + ph),
            (cx - pw / 2 + sk * 0.6, by + ph),
        ]
        ax.add_patch(Polygon(poly, closed=True, facecolor=fills[k], edgecolor=BLK, lw=0.7, zorder=zorder + k * 0.2))


def _draw_3d_detector_model(ax, x, y, w, h, zorder=4):
    """Draw a 3D isometric encoder-decoder / detector slab architecture icon."""
    # 5 thin 3D slabs forming a sleek hourglass model schematic
    specs = [
        (0.00, 0.13, 0.88, PAL["teal_l"], PAL["teal_m"], PAL["teal_d"]),
        (0.20, 0.11, 0.66, PAL["blue_l"], PAL["blue_m"], PAL["blue_d"]),
        (0.39, 0.11, 0.46, PAL["sand_l"], PAL["sand_m"], PAL["sand_d"]),
        (0.58, 0.11, 0.66, PAL["blue_l"], PAL["blue_m"], PAL["blue_d"]),
        (0.77, 0.13, 0.88, PAL["teal_l"], PAL["teal_m"], PAL["teal_d"]),
    ]
    dx, dy = w * 0.10, h * 0.16
    for xf, wf, hf, c1, c2, c3 in specs:
        fh = h * 0.82 * hf
        sy = y + (h * 0.82 - fh) / 2
        _draw_3d_cube(ax, x + w * xf, sy, w * wf, fh, dx, dy, c1, c2, c3, lw=0.65, zorder=zorder + xf)


def _draw_3d_engine_block(ax, x, y, w, h, fc1, fc2, fc3, label="", fs=10.0, zorder=4):
    """Draw a compact 3D isometric engine cube with front label."""
    fw, fh = w * 0.78, h * 0.74
    dx, dy = w * 0.20, h * 0.22
    _draw_3d_cube(ax, x, y, fw, fh, dx, dy, fc1, fc2, fc3, lw=0.75, zorder=zorder)
    if label:
        ax.text(x + fw / 2, y + fh / 2, label, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=BLK, linespacing=1.1, zorder=zorder + 1)


def _draw_3d_cylinder(ax, x, y, w, h, fc_body, fc_top, label="", fs=9.5, zorder=4):
    """Draw a classic 3D database/cache cylinder with thin black strokes."""
    eh = h * 0.24
    ax.add_patch(Ellipse((x + w / 2, y + eh / 2), w, eh, facecolor=fc_body, edgecolor=BLK, lw=0.75, zorder=zorder))
    ax.add_patch(Rectangle((x, y + eh / 2), w, h - eh, facecolor=fc_body, edgecolor="none", zorder=zorder + 0.1))
    ax.plot([x, x], [y + eh / 2, y + h - eh / 2], color=BLK, lw=0.75, zorder=zorder + 0.2)
    ax.plot([x + w, x + w], [y + eh / 2, y + h - eh / 2], color=BLK, lw=0.75, zorder=zorder + 0.2)
    ax.add_patch(Ellipse((x + w / 2, y + h - eh / 2), w, eh, facecolor=fc_top, edgecolor=BLK, lw=0.75, zorder=zorder + 0.3))
    if label:
        ax.text(x + w / 2, y + h * 0.44, label, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=BLK, linespacing=1.08, zorder=zorder + 1)


def _draw_mini_bars(ax, x, y, w, h, vals, cols, labels, fs=9.5, zorder=4):
    """Draw crisp bar chart with thin black outlines and black Times New Roman labels."""
    ax.plot([x, x + w], [y, y], color=BLK, lw=0.8, zorder=zorder)
    bw = w / (len(vals) * 1.65)
    for i, (v, c, lb) in enumerate(zip(vals, cols, labels)):
        bx = x + (i + 0.5) * (w / len(vals)) - bw / 2
        bh = v * h * 0.82
        ax.add_patch(Rectangle((bx, y), bw, bh, facecolor=c, edgecolor=BLK, lw=0.7, zorder=zorder + 0.5))
        ax.text(bx + bw / 2, y - h * 0.10, lb, ha="center", va="top", fontsize=fs, color=BLK, zorder=zorder + 1)


def _draw_mini_spectrum(ax, x, y, w, h, is_target=True, zorder=4):
    """Draw mini candidate vs affine background fit curve with thin black frame."""
    t = np.linspace(0, 1, 32)
    bg = 0.25 + 0.45 * np.exp(-((t - 0.35) / 0.28) ** 2) + 0.15 * np.sin(5 * t) * 0.3
    if is_target:
        cand = bg * 1.1 + 0.28 * np.exp(-((t - 0.68) / 0.14) ** 2) - 0.15 * np.exp(-((t - 0.25) / 0.12) ** 2)
        fit = bg * 1.15
        c_col = PAL["teal_d"]
        f_col = PAL["teal_m"]
    else:
        cand = bg * 1.35 + 0.05
        fit = bg * 1.35 + 0.04
        c_col = PAL["rose_d"]
        f_col = PAL["rose_m"]
    all_v = np.concatenate([bg, cand, fit])
    lo, hi = all_v.min(), all_v.max() + 1e-6
    yn = lambda arr: y + (0.10 + 0.80 * (arr - lo) / (hi - lo)) * h
    xs = x + t * w
    ax.plot(xs, yn(fit), color=BLK, ls="--", lw=0.85, zorder=zorder + 0.5)
    ax.plot(xs, yn(cand), color=c_col, lw=1.4, zorder=zorder + 1)
    ax.fill_between(xs, yn(cand), yn(fit), color=f_col, alpha=0.55, zorder=zorder + 0.3)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=BLK, lw=0.7, zorder=zorder))


def _draw_mini_rings(ax, cx, cy, r_max, zorder=4):
    """Draw concentric target core + 3 background rings with thin black edges."""
    for r, ls, fc in [(r_max, ":", "#FFFFFF"), (r_max * 0.68, "--", PAL["blue_l"]), (r_max * 0.38, "-", PAL["rose_l"])]:
        ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor=BLK, lw=0.7, linestyle=ls, zorder=zorder))
    ax.add_patch(Circle((cx, cy), r_max * 0.16, facecolor=PAL["rose_d"], edgecolor=BLK, lw=0.6, zorder=zorder + 1))


def build_fig_principle() -> None:
    """Fig. 1: Thin black lines, large black Times New Roman, transparent outer frames."""
    fig, ax = plt.subplots(figsize=(10.6, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # (a) Top outer frame: NO background fill, thin black dashed border
    _box(ax, 0.008, 0.595, 0.984, 0.39, fc="none", lw=0.9, ls="--", r=0.012, zorder=1)
    ax.text(0.022, 0.955, "(a) Blind Iterative Refinement (IRW-GRX): Self-Feedback Collapse",
            fontsize=12.5, fontweight="bold", color=BLK, va="center", zorder=5)

    # Box A1
    _box(ax, 0.025, 0.635, 0.195, 0.285, title="Initial Scores $S_0$", hdr_fc=PAL["rose_l"], title_fs=11.5)
    _draw_mini_bars(ax, 0.048, 0.690, 0.15, 0.135, [0.72, 0.78, 0.18],
                    [PAL["teal_d"], PAL["rose_d"], PAL["blue_d"]], ["Tgt", "Roof", "BG"], fs=10.0)

    # Box A2
    _box(ax, 0.260, 0.635, 0.195, 0.285, title="Blind Downweight",
         sub="Score-only rule:\n$w_{\\mathrm{Tgt}}\\downarrow$ & $w_{\\mathrm{Roof}}\\downarrow$",
         hdr_fc=PAL["rose_l"], title_fs=11.5, sub_fs=10.8)

    # Box A3
    _box(ax, 0.495, 0.635, 0.215, 0.285, title="Prop. 1 Amplification", hdr_fc=PAL["rose_l"], title_fs=11.5)
    _draw_mini_bars(ax, 0.522, 0.690, 0.16, 0.135, [0.40, 0.98, 0.07],
                    [PAL["teal_d"], PAL["rose_d"], PAL["blue_d"]], ["Tgt", "Roof!", "BG"], fs=10.0)

    # Box A4
    _box(ax, 0.750, 0.635, 0.225, 0.285, title="Low-FPR Collapse",
         sub="False alarm evicts targets\n12/15 scenes degraded\n(Worst: $-0.343$)",
         hdr_fc=PAL["rose_l"], title_fs=11.5, sub_fs=10.5)

    _arr(ax, (0.220, 0.775), (0.260, 0.775))
    _arr(ax, (0.455, 0.775), (0.495, 0.775))
    _arr(ax, (0.710, 0.775), (0.750, 0.775))
    _arr(ax, (0.602, 0.635), (0.358, 0.635), rad=-0.16, ls="--",
         label="Unchecked Feedback", lpos=(0.480, 0.606), fs=10.2)

    # (b) Bottom outer frame: NO background fill, thin black solid border
    _box(ax, 0.008, 0.015, 0.984, 0.555, fc="none", lw=0.95, r=0.012, zorder=1)
    ax.text(0.022, 0.540, "(b) Proposed PSR-Agent: Physics-Guided Reasoning & Safeguarded Refinement",
            fontsize=12.5, fontweight="bold", color=BLK, va="center", zorder=5)

    # Step 1: 3D Cube + Rings
    _box(ax, 0.022, 0.225, 0.170, 0.285, title="1. Multi-Scale Propose", hdr_fc=PAL["blue_l"], title_fs=11.0)
    _draw_3d_hsi_cube(ax, 0.036, 0.295, 0.062, 0.110, label_dims=False)
    _draw_mini_rings(ax, 0.148, 0.345, 0.033)
    ax.text(0.107, 0.252, "Rank-tail $R_1\\dots R_K$", ha="center", va="center", fontsize=10.0, color=BLK, zorder=5)

    # Step 2: Material vs Gain curves
    _box(ax, 0.214, 0.225, 0.180, 0.285, title="2. Physical Evidence", hdr_fc=PAL["teal_l"], title_fs=11.0)
    _draw_mini_spectrum(ax, 0.226, 0.292, 0.072, 0.115, is_target=True)
    _draw_mini_spectrum(ax, 0.310, 0.292, 0.072, 0.115, is_target=False)
    ax.text(0.262, 0.254, "Material", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.346, 0.254, "Gain-only", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    # Step 3: Agent Reasoning
    _box(ax, 0.416, 0.225, 0.178, 0.285, title="3. Agent Reasoning",
         sub="Anonymous JSON\nTARGET / BG / ART\nAnti-hallucination\nschema validator",
         hdr_fc=PAL["lav_l"], title_fs=11.0, sub_fs=10.0)

    # Step 4: Safeguarded Gate
    _box(ax, 0.616, 0.225, 0.175, 0.285, title="4. Safeguarded Gate",
         sub="Tgt $w\\downarrow$ | BG $w\\uparrow$\nDrift $\\delta_A \\leq 0.25$\nPaired $S_B$ vs. $S_C$\nAuto rollback",
         hdr_fc=PAL["teal_l"], title_fs=11.0, sub_fs=10.0)

    # Step 5: Certified Output
    _box(ax, 0.813, 0.225, 0.164, 0.285, title="5. Certified Output", hdr_fc=PAL["blue_l"], title_fs=11.0)
    _draw_mini_bars(ax, 0.830, 0.312, 0.130, 0.110, [0.92, 0.22, 0.08],
                    [PAL["teal_d"], PAL["rose_d"], PAL["blue_d"]], ["Tgt", "Roof", "BG"], fs=9.5)
    ax.text(0.895, 0.246, "Prop. 3 Certified", ha="center", va="center", fontsize=9.8, fontweight="bold", color=BLK, zorder=5)

    _arr(ax, (0.192, 0.365), (0.214, 0.365))
    _arr(ax, (0.394, 0.365), (0.416, 0.365))
    _arr(ax, (0.594, 0.365), (0.616, 0.365))
    _arr(ax, (0.791, 0.365), (0.813, 0.365))

    # Inner probe box
    _box(ax, 0.355, 0.095, 0.300, 0.082, title="Counterfactual Probe (PROBE_BACKGROUND)",
         sub="Temporary $w+0.25\\mathbf{1}_{C_R}$ drift & rank impact",
         fc="#FFFFFF", title_fs=10.2, sub_fs=9.6, r=0.010)
    _arr(ax, (0.468, 0.225), (0.468, 0.177), label="QUERY", lpos=(0.422, 0.201), fs=9.5)
    _arr(ax, (0.542, 0.177), (0.542, 0.225), label="Metrics", lpos=(0.592, 0.201), fs=9.5)

    # Clean orthogonal outer loop (thin black)
    ax.plot([0.703, 0.703, 0.107], [0.225, 0.050, 0.050], color=BLK, lw=0.95, zorder=4)
    _arr(ax, (0.107, 0.050), (0.107, 0.225), lw=0.95)
    ax.text(0.41, 0.050, "Accepted Outer Loop ($t = 1\\dots T_{\\max}$): Feed Purified $(w_{t+1}, S_{t+1})$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=BLK,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=BLK, lw=0.75), zorder=6)

    fig.tight_layout(pad=0.12)
    fig.savefig(FIG_DIR / "fig_principle.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_principle.png", bbox_inches="tight")
    plt.close(fig)


def build_fig_architecture() -> None:
    """Fig. 2: Thin black lines, large black Times New Roman, transparent outer boxes, 3D data & model icons."""
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Three outer module containers: NO fill, thin black border
    _box(ax, 0.008, 0.235, 0.304, 0.745, fc="none", lw=0.9, ls="--", r=0.012, zorder=1)
    ax.text(0.160, 0.950, "Module I: Proposal & Evidence", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=BLK, zorder=5)

    _box(ax, 0.336, 0.235, 0.316, 0.745, fc="none", lw=0.9, ls="--", r=0.012, zorder=1)
    ax.text(0.494, 0.950, "Module II: Agentic Reasoning", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=BLK, zorder=5)

    _box(ax, 0.676, 0.235, 0.316, 0.745, fc="none", lw=0.9, ls="--", r=0.012, zorder=1)
    ax.text(0.834, 0.950, "Module III: Safeguarded Update", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=BLK, zorder=5)

    # --- MODULE I: 3D Cube Input + 3D Feature Pyramid + Descriptor ---
    _box(ax, 0.024, 0.725, 0.272, 0.190, fc="#FFFFFF", lw=0.85, r=0.010)
    _draw_3d_hsi_cube(ax, 0.046, 0.768, 0.084, 0.118, label_dims=True, fs=9.2)
    ax.text(0.214, 0.855, "Hyperspectral Cube $X$", ha="center", va="center", fontsize=11.2, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.214, 0.785, "3 Separated Views:\nNative / Robust / Net", ha="center", va="center", fontsize=10.0, color=BLK, linespacing=1.18, zorder=5)

    _box(ax, 0.024, 0.500, 0.272, 0.180, fc="#FFFFFF", lw=0.85, r=0.010)
    _draw_3d_pyramid(ax, 0.036, 0.520, 0.095, 0.138)
    ax.text(0.214, 0.625, "Multi-Scale Proposer", ha="center", va="center", fontsize=11.2, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.214, 0.550, "Rank-tail $\\sigma\\in\\{0,0.8,1.6,3.2\\}$\n+ Secondary Channel", ha="center", va="center", fontsize=9.8, color=BLK, linespacing=1.18, zorder=5)

    _box(ax, 0.024, 0.270, 0.272, 0.185, title="Spectral-Spatial Descriptor", hdr_fc=PAL["blue_l"], title_fs=11.0)
    _draw_mini_rings(ax, 0.072, 0.335, 0.030)
    _draw_mini_spectrum(ax, 0.118, 0.292, 0.070, 0.085, is_target=True)
    ax.text(0.242, 0.335, "Material/Gain\nEdge & FFT\nAux. CRD", ha="center", va="center", fontsize=9.8, color=BLK, linespacing=1.15, zorder=5)

    _arr(ax, (0.160, 0.725), (0.160, 0.680))
    _arr(ax, (0.160, 0.500), (0.160, 0.455))

    # --- MODULE II: Packet + 3D Engine Cubes + 3D Cache Cylinder ---
    _box(ax, 0.354, 0.755, 0.280, 0.155, title="Anonymous JSON Packet",
         sub="GT-free, SHA-256 hashed (R001..R016)", fc="#FFFFFF", hdr_fc=PAL["lav_l"], title_fs=11.0, sub_fs=9.8)

    # 3D isometric engine blocks for Engine D & Engine E
    _draw_3d_engine_block(ax, 0.358, 0.515, 0.130, 0.180, PAL["lav_l"], PAL["lav_m"], PAL["lav_d"],
                          label="Engine D\nPhysics Rules", fs=10.0)
    _draw_3d_engine_block(ax, 0.506, 0.515, 0.130, 0.180, PAL["sand_l"], PAL["sand_m"], PAL["sand_d"],
                          label="Engine E\nLLM + Probe", fs=10.0)

    # Validator & 3D Cache Cylinder
    _box(ax, 0.354, 0.270, 0.280, 0.185, title="Validator & Replay Cache", hdr_fc=PAL["lav_l"], title_fs=11.0)
    _draw_3d_cylinder(ax, 0.372, 0.285, 0.072, 0.105, PAL["teal_l"], PAL["teal_m"], label="SHA-256", fs=8.8)
    ax.text(0.540, 0.335, "Schema & Evidence Check\nAtomic 0-API replay_strict",
            ha="center", va="center", fontsize=9.8, color=BLK, linespacing=1.18, zorder=5)

    _arr(ax, (0.296, 0.362), (0.354, 0.832), rad=-0.08)
    _arr(ax, (0.415, 0.755), (0.415, 0.695))
    _arr(ax, (0.565, 0.755), (0.565, 0.695))
    _arr(ax, (0.494, 0.515), (0.494, 0.455))

    # --- MODULE III: Weight Controller + 3D Detector Model + 4-Layer Gate ---
    _box(ax, 0.694, 0.745, 0.280, 0.165, title="Budgeted Weight Controller",
         sub="Damped $w^{\\mathrm{trial}}$; $M_-, M_+, N_{\\mathrm{eff}}$",
         fc="#FFFFFF", hdr_fc=PAL["teal_l"], title_fs=11.0, sub_fs=10.0)

    _box(ax, 0.694, 0.500, 0.280, 0.195, title="Pluggable Detector Models", hdr_fc=PAL["teal_l"], title_fs=11.0)
    _draw_3d_detector_model(ax, 0.708, 0.520, 0.112, 0.105)
    ax.text(0.900, 0.575, "GRX / CRD / Auto-AD\nPDBSNet / GT-HAD\nPaired $S_C, S_B$",
            ha="center", va="center", fontsize=9.2, color=BLK, linespacing=1.14, zorder=5)

    _box(ax, 0.694, 0.270, 0.280, 0.185, title="4-Layer Gate & Prop. 3",
         sub="Drift $(\\delta_A, h_t)$ + Utility + Rollback\nCertified Rank Projection",
         fc="#FFFFFF", hdr_fc=PAL["teal_l"], title_fs=11.0, sub_fs=9.8)

    _arr(ax, (0.634, 0.362), (0.694, 0.825), rad=-0.08)
    _arr(ax, (0.834, 0.745), (0.834, 0.695))
    _arr(ax, (0.834, 0.500), (0.834, 0.455))

    # Outer closed loop (thin black)
    ax.plot([0.694, 0.664, 0.664, 0.160], [0.362, 0.362, 0.192, 0.192], color=BLK, lw=0.95, zorder=4)
    _arr(ax, (0.160, 0.192), (0.160, 0.270), lw=0.95)
    ax.text(0.420, 0.192, "Accepted Outer Iteration ($t \\leftarrow t+1$)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=BLK,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=BLK, lw=0.75), zorder=6)

    # Firewall (thin black dashed) + Offline Eval (no outer fill)
    ax.plot([0.008, 0.992], [0.140, 0.140], color=BLK, lw=0.9, ls="--", zorder=4)
    ax.text(0.500, 0.140, "Zero-Leakage Firewall (Ground Truth Strictly Isolated Offline)", ha="center", va="center",
            fontsize=10.2, fontweight="bold", color=BLK,
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec=BLK, lw=0.75), zorder=6)

    _box(ax, 0.008, 0.015, 0.984, 0.095, fc="none", lw=0.85, r=0.010, zorder=1)
    _box(ax, 0.032, 0.030, 0.285, 0.065, title="Offline GT & SHA-256 Manifest", fc="#FFFFFF", title_fs=10.5, r=0.008)
    _box(ax, 0.357, 0.030, 0.285, 0.065, title="Frozen 3D-ROC & Low-FPR Suite", fc="#FFFFFF", title_fs=10.5, r=0.008)
    _box(ax, 0.682, 0.030, 0.285, 0.065, title="Bootstrap CI & RQ4 Stress Audit", fc="#FFFFFF", title_fs=10.5, r=0.008)
    _arr(ax, (0.834, 0.270), (0.834, 0.095), ls=":")
    _arr(ax, (0.317, 0.062), (0.357, 0.062))
    _arr(ax, (0.642, 0.062), (0.682, 0.062))

    fig.tight_layout(pad=0.12)
    fig.savefig(FIG_DIR / "fig_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_architecture.png", bbox_inches="tight")
    plt.close(fig)


def build_module_schematics() -> None:
    """Build 3 single-column schematics: thin black lines, large black Times New Roman, no outer fill."""
    # --- MODULE I SCHEMATIC ---
    fig, ax = plt.subplots(figsize=(5.6, 2.35))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, 0.008, 0.03, 0.984, 0.94, fc="none", lw=0.85, r=0.015, zorder=1)

    _box(ax, 0.028, 0.11, 0.278, 0.78, title="4-Scale Rank-Tail", hdr_fc=PAL["blue_l"], title_fs=11.2)
    _draw_3d_pyramid(ax, 0.062, 0.28, 0.210, 0.38)
    ax.text(0.167, 0.185, "$\\sigma\\in\\{0,0.8,1.6,3.2\\}$", ha="center", va="center", fontsize=10.0, color=BLK, zorder=5)

    _box(ax, 0.352, 0.11, 0.278, 0.78, title="Core & 3 BG Rings", hdr_fc=PAL["teal_l"], title_fs=11.2)
    _draw_mini_rings(ax, 0.491, 0.47, 0.118)
    ax.text(0.491, 0.185, "$A_r$: $(1,4],(4,8],(8,15]$", ha="center", va="center", fontsize=9.8, color=BLK, zorder=5)

    _box(ax, 0.676, 0.11, 0.296, 0.78, title="Material vs. Gain Fit", hdr_fc=PAL["sand_l"], title_fs=11.2)
    _draw_mini_spectrum(ax, 0.706, 0.285, 0.236, 0.355, is_target=True)
    ax.text(0.824, 0.185, "$c\\approx g_r^* a_r+b_r^*\\mathbf{1}$", ha="center", va="center", fontsize=10.2, color=BLK, zorder=5)

    _arr(ax, (0.306, 0.50), (0.352, 0.50))
    _arr(ax, (0.630, 0.50), (0.676, 0.50))
    fig.tight_layout(pad=0.08)
    fig.savefig(FIG_DIR / "fig_mod1_bridge.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_mod1_bridge.png", bbox_inches="tight")
    plt.close(fig)

    # --- MODULE II SCHEMATIC ---
    fig, ax = plt.subplots(figsize=(5.6, 2.35))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, 0.008, 0.03, 0.984, 0.94, fc="none", lw=0.85, r=0.015, zorder=1)

    _box(ax, 0.025, 0.36, 0.195, 0.50, title="JSON Packet", sub="Anonymous\nSHA-256 tag", hdr_fc=PAL["lav_l"], title_fs=10.8, sub_fs=9.8)
    _box(ax, 0.268, 0.48, 0.232, 0.42, title="LLM Agent (E)", sub="INITIAL $\\to$ REVIEW", hdr_fc=PAL["lav_l"], title_fs=10.8, sub_fs=9.0)
    _box(ax, 0.268, 0.09, 0.232, 0.24, title="PROBE_BG", sub="$w+0.25\\mathbf{1}_{C_R}$", fc="#FFFFFF", title_fs=10.2, sub_fs=9.8)
    _box(ax, 0.546, 0.36, 0.205, 0.50, title="Validator", sub="Schema & Refs\nBad $\\to$ ABSTAIN", hdr_fc=PAL["rose_l"], title_fs=10.8, sub_fs=9.6)
    _draw_3d_cylinder(ax, 0.802, 0.34, 0.168, 0.52, PAL["teal_l"], PAL["teal_m"], label="SHA-256\nCache\n0-API", fs=10.0)

    _arr(ax, (0.220, 0.64), (0.268, 0.64))
    _arr(ax, (0.342, 0.48), (0.342, 0.33), label="QUERY", lpos=(0.292, 0.405), fs=9.2)
    _arr(ax, (0.428, 0.33), (0.428, 0.48), label="Drift", lpos=(0.474, 0.405), fs=9.2)
    _arr(ax, (0.500, 0.64), (0.546, 0.64))
    _arr(ax, (0.751, 0.60), (0.802, 0.60))
    fig.tight_layout(pad=0.08)
    fig.savefig(FIG_DIR / "fig_mod2_agent.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_mod2_agent.png", bbox_inches="tight")
    plt.close(fig)

    # --- MODULE III SCHEMATIC ---
    fig, ax = plt.subplots(figsize=(5.6, 2.55))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, 0.008, 0.03, 0.984, 0.94, fc="none", lw=0.85, r=0.015, zorder=1)

    _box(ax, 0.025, 0.21, 0.215, 0.68, title="Shadow Refit", sub="Paired $S_C, S_B$\n$\\gamma\\in\\{.5,.25,.125\\}$",
         hdr_fc=PAL["teal_l"], title_fs=10.8, sub_fs=9.6)
    _box(ax, 0.278, 0.21, 0.238, 0.68, title="Gates 1–3", sub="G1: $\\delta_A\\leq 0.25$\nG2: $\\Delta J\\geq 0.001$\nG3: $S_B \\succ S_C$",
         hdr_fc=PAL["teal_l"], title_fs=10.8, sub_fs=9.8)
    _box(ax, 0.554, 0.21, 0.168, 0.68, title="Decision", sub="Pass: Accept\nFail: $\\gamma/2$\nor Rollback",
         hdr_fc=PAL["sand_l"], title_fs=10.8, sub_fs=9.6)

    # Prop. 3 Rank Projection visual
    _box(ax, 0.760, 0.21, 0.215, 0.68, title="Prop. 3 Proj.", hdr_fc=PAL["blue_l"], title_fs=10.8)
    for r_i, y_r in enumerate([0.59, 0.47, 0.35, 0.24]):
        ax.add_patch(Rectangle((0.780, y_r), 0.052, 0.072, fc=PAL["blue_l"], ec=BLK, lw=0.7, zorder=4))
        ax.add_patch(Rectangle((0.902, y_r), 0.052, 0.072, fc=PAL["teal_l"], ec=BLK, lw=0.7, zorder=4))
        ax.text(0.806, y_r + 0.036, f"$r_{r_i+1}$", ha="center", va="center", fontsize=9.8, color=BLK, zorder=5)
        ax.text(0.928, y_r + 0.036, f"$r'_{r_i+1}$", ha="center", va="center", fontsize=9.8, color=BLK, zorder=5)
    _arr(ax, (0.834, 0.625), (0.900, 0.506), lw=0.85)
    _arr(ax, (0.834, 0.506), (0.900, 0.625), lw=0.85)
    _arr(ax, (0.834, 0.386), (0.900, 0.386), lw=0.85)
    _arr(ax, (0.834, 0.276), (0.900, 0.276), lw=0.85)
    ax.text(0.868, 0.125, "Drop $\\leq d$", ha="center", va="center", fontsize=10.2, fontweight="bold", color=BLK, zorder=5)

    _arr(ax, (0.240, 0.55), (0.278, 0.55))
    _arr(ax, (0.516, 0.55), (0.554, 0.55))
    _arr(ax, (0.722, 0.55), (0.760, 0.55))
    _arr(ax, (0.638, 0.21), (0.132, 0.21), rad=-0.15, ls="--", label="Backtrack $\\gamma/2$", lpos=(0.385, 0.122), fs=9.8)

    fig.tight_layout(pad=0.08)
    fig.savefig(FIG_DIR / "fig_mod3_safeguard.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_mod3_safeguard.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_fig_principle()
    build_fig_architecture()
    build_module_schematics()
    print("Generated all 5 Times New Roman 3D IEEE schematics successfully!")
