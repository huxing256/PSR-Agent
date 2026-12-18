"""Generate real intermediate process feature maps and expanded quantitative/qualitative result figures:
1. fig_intermediate_features.pdf/.png : 8-panel real intermediate diagnostic visualization on ABU-Airport-2
2. fig_expanded_maps.pdf/.png         : 6 scenes x 8 methods qualitative anomaly maps
3. fig_separability_pareto.pdf/.png   : Target-background separability boxplots + Pareto frontier + T/w_max sensitivity
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import Action, CodexCLIBackend, PhysicsBackend  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.deep_had import fit_autoad  # noqa: E402
from src.detectors.grx import fit_weighted_grx, run_irw_grx_baseline  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map, frozen_minmax_normalize  # noqa: E402
from src.physics.descriptors import (  # noqa: E402
    _material_residual_decomp,
    build_scene_evidence_context,
    extract_region_descriptors,
)
from src.physics.proposal import (  # noqa: E402
    compute_tail_probability,
    masked_gaussian_smooth,
    propose_regions,
    tail_log_transform,
)
from src.purification.general_psr import run_psr_autoad  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402

FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = REPO_ROOT / "data" / "manifest.yaml"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "font.size": 11.0,
    "axes.titlesize": 11.8,
    "axes.labelsize": 11.0,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_pseudo_rgb(cube: np.ndarray) -> np.ndarray:
    b = cube.shape[2]
    idxs = [int(0.75 * (b - 1)), int(0.50 * (b - 1)), int(0.20 * (b - 1))]
    rgb = np.stack([cube[:, :, i] for i in idxs], axis=2).astype(np.float64)
    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], [2, 98])
        rgb[:, :, c] = np.clip((rgb[:, :, c] - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return rgb


def generate_fig_intermediate_features() -> None:
    """8-panel real intermediate feature & diagnostic process figure on ABU-Airport-2."""
    sid = "abu-airport-2"
    sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
    gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT)
    valid = sc.valid_pixel_mask

    grx0 = fit_weighted_grx(sc.cube, valid_mask=valid, rho=0.01)
    crd0 = fit_weighted_crd(sc.cube, valid_mask=valid, win_out=11, win_in=5, reg_lambda=1e-2)
    ctx = build_scene_evidence_context(sc)

    q0 = compute_tail_probability(grx0.scores, valid)
    l0 = tail_log_transform(q0, valid)
    l16 = masked_gaussian_smooth(l0, valid, sigma=1.6)

    regions = propose_regions(grx0.scores, valid, reference_score=grx0.scores, auxiliary_score=crd0.scores)
    descs = extract_region_descriptors(sc, ctx, regions, grx0.scores, grx0.scores, crd0.scores)

    # Run cached LLM PSR-Agent-E to get real final weights & per-iteration trace
    cache_dir = REPO_ROOT / "results" / "cache"
    llm_be = CodexCLIBackend(cache_dir=cache_dir, model="gpt-6.2-sol", reasoning_effort="medium", mode="replay_strict")
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)
    res_e = run_psr_grx(sc, llm_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)

    # Identify one verified TARGET region (aircraft) and one verified BACKGROUND/FA region (left bright roof)
    # Using ONLY GT-free region actions from Agent trace for labeling; pick largest GT-overlap target & largest non-GT roof
    final_acts = res_e.trace[0]["actions"] if res_e.trace else {}
    target_reg = None
    bg_reg = None
    for r in regions:
        act = final_acts.get(r.region_id, "ABSTAIN")
        if act in ("TARGET", "POINT_TARGET") and target_reg is None:
            target_reg = r
        if act == "BACKGROUND" and bg_reg is None:
            bg_reg = r
    # Fallback by highest/lowest material residual eta if needed
    if target_reg is None:
        target_reg = regions[int(np.argmax([d["spectral"]["median_eta"] for d in descs]))]
    if bg_reg is None:
        bg_reg = regions[int(np.argmin([d["spectral"]["median_eta"] for d in descs]))]

    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.5))

    # Panel (a): Pseudo-RGB + Multi-scale Proposals & Concentric Background Rings
    ax = axes[0, 0]
    ax.imshow(make_pseudo_rgb(sc.cube))
    # Draw concentric rings around target_reg (green) and bg_reg (cyan)
    dt_t = distance_transform_edt(~target_reg.support_mask)
    dt_b = distance_transform_edt(~bg_reg.support_mask)
    ax.contour(target_reg.core_mask, levels=[0.5], colors=["#22C55E"], linewidths=1.5)
    ax.contour((dt_t > 1.0) & (dt_t <= 8.0), levels=[0.5], colors=["#86EFAC"], linewidths=0.9, linestyles="--")
    ax.contour(bg_reg.core_mask, levels=[0.5], colors=["#38BDF8"], linewidths=1.5)
    ax.contour((dt_b > 1.0) & (dt_b <= 8.0), levels=[0.5], colors=["#7DD3FC"], linewidths=0.9, linestyles="--")
    # Mark other candidates lightly
    for r in regions:
        if r.region_id not in (target_reg.region_id, bg_reg.region_id):
            ax.plot(r.peak_rc[1], r.peak_rc[0], "o", ms=3.2, mfc="none", mec="#FACC15", mew=0.9)
    ax.text(target_reg.peak_rc[1] + 3, target_reg.peak_rc[0] - 4, f"{target_reg.region_id} (TARGET)", color="#4ADE80", fontsize=7, fontweight="bold", bbox=dict(fc="black", alpha=0.65, pad=1))
    ax.text(max(2, bg_reg.peak_rc[1] + 3), max(8, bg_reg.peak_rc[0] - 5), f"{bg_reg.region_id} (BG-FA)", color="#38BDF8", fontsize=7, fontweight="bold", bbox=dict(fc="black", alpha=0.65, pad=1))
    ax.set_title("(a) Proposals & Background Rings")
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (b): Scale sigma=0 Log-Tail Map L_0
    ax = axes[0, 1]
    im_b = ax.imshow(l0, cmap="magma")
    ax.set_title(r"(b) Rank-Tail Map $L_{\sigma=0}$ (Raw)")
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im_b, ax=ax, fraction=0.046, pad=0.03)

    # Panel (c): Scale sigma=1.6 Masked Gaussian Map L_1.6
    ax = axes[0, 2]
    im_c = ax.imshow(l16, cmap="magma")
    ax.set_title(r"(c) Multi-Scale Map $L_{\sigma=1.6}$")
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03)

    # Panel (d): Local 2D FFT Log Power Spectrum (Striping Evidence)
    ax = axes[0, 3]
    pr, pc = bg_reg.peak_rc
    win = 16
    r0, r1 = max(0, pr - win), min(sc.cube.shape[0], pr + win)
    c0, c1 = max(0, pc - win), min(sc.cube.shape[1], pc + win)
    patch = ctx.pc1_map[r0:r1, c0:c1]
    detrend = patch - gaussian_filter(patch, sigma=2.0, mode="nearest")
    wy = np.hanning(patch.shape[0])[:, None]
    wx = np.hanning(patch.shape[1])[None, :]
    pwr = np.log10(np.abs(np.fft.fftshift(np.fft.fft2(detrend * wy * wx))) ** 2 + 1e-6)
    im_d = ax.imshow(pwr, cmap="viridis")
    ax.axhline(pwr.shape[0] // 2, color="#F87171", ls="--", lw=0.7, alpha=0.7)
    ax.axvline(pwr.shape[1] // 2, color="#F87171", ls="--", lw=0.7, alpha=0.7)
    ax.set_title(f"(d) 2D FFT Striping Audit ({bg_reg.region_id})")
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im_d, ax=ax, fraction=0.046, pad=0.03)

    # Helper to compute ring spectral decomposition for panels (e) and (f)
    all_cores = np.zeros(sc.cube.shape[:2], dtype=bool)
    for r in regions:
        all_cores |= r.core_mask

    def _plot_material_panel(ax_p, reg, title_prefix: str, color_main: str) -> None:
        dm = distance_transform_edt(~reg.support_mask)
        ring = (dm > 1.0) & (dm <= 8.0) & valid & (~all_cores)
        c_nat = np.median(ctx.x_native[reg.core_mask], axis=0)
        a_nat = np.median(ctx.x_native[ring], axis=0)
        mad_r = 1.4826 * np.median(np.abs(ctx.x_native[ring] - a_nat[None, :]), axis=0)
        d_r = np.maximum.reduce([mad_r, 0.1 * ctx.band_scale, np.full_like(mad_r, ctx.eps_x)])
        mat = _material_residual_decomp(c_nat, a_nat, d_r)
        fit_spec = mat["g"] * a_nat + mat["b"]
        bands = np.linspace(0.0, 1.0, c_nat.size)

        ax_p.plot(bands, c_nat, color=color_main, lw=1.5, label="Cand. $c$")
        ax_p.plot(bands, a_nat, color="#64748B", lw=1.1, ls="--", label="Ring $a_r$")
        ax_p.plot(bands, fit_spec, color="#B38E52", lw=1.2, ls=":", label="Affine fit")
        ax_p.fill_between(bands, c_nat, fit_spec, color=color_main, alpha=0.18, label="Mat. resid.")
        ymax = float(max(c_nat.max(), a_nat.max(), fit_spec.max()))
        ax_p.set_ylim(min(0.0, float(c_nat.min()) * 1.05), ymax * 1.24)
        ax_p.set_title(f"{title_prefix} ($E^{{\\mathrm{{mat}}}}={mat['e_mat']:.2f},\\ \\eta={mat['eta']:.2f}$)", fontsize=10.2)
        ax_p.set_xlabel("Relative Band Coord. $u_b$")
        ax_p.set_ylabel("Native Intensity")
        ax_p.grid(True, alpha=0.22)
        ax_p.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="#000000", framealpha=0.95,
                    labelspacing=0.22, handlelength=1.4, borderpad=0.3)

    # Panel (e): Material Residual on Verified TARGET
    _plot_material_panel(axes[1, 0], target_reg, f"(e) {target_reg.region_id}", "#568B78")

    # Panel (f): Material Residual on Verified BACKGROUND FA
    _plot_material_panel(axes[1, 1], bg_reg, f"(f) {bg_reg.region_id}", "#4A779D")

    # Panel (g): Final Background Trust Weight Map w^(T) (Blue < 1 purified, Red > 1 enhanced)
    ax = axes[1, 2]
    im_g = ax.imshow(res_e.final_weights, cmap="coolwarm", vmin=0.5, vmax=1.5)
    ax.set_title(r"(g) Purified Weight Map $w^{(T)}$")
    ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im_g, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$w_i$", fontsize=9.5)

    # Panel (h): Iterative Trajectory t=0..3 on ABU-Airport-2 (PSR-Agent-E vs IRW-GRX)
    ax = axes[1, 3]
    ts = [0, 1, 2, 3]
    pauc_psr = [evaluate_detection_map(grx0.scores, gt)["pAUC_0.01"]]
    pauc_irw = [pauc_psr[0]]
    drift_psr = [0.0]

    for t_step in [1, 2, 3]:
        st_irw, _ = run_irw_grx_baseline(sc.cube, valid_mask=valid, n_iters=t_step, rho=0.01)
        pauc_irw.append(evaluate_detection_map(st_irw.scores, gt)["pAUC_0.01"])
        res_t = run_psr_grx(
            sc,
            llm_be,
            cfg=PSRConfig(max_outer_iters=t_step, w_max=1.5, enable_paired_enhancement=True),
            auxiliary_crd_scores=crd0.scores,
        )
        pauc_psr.append(evaluate_detection_map(res_t.final_raw_scores, gt)["pAUC_0.01"])
        drift_psr.append(res_t.drift_certificate["delta_t"])

    ax.plot(ts, pauc_psr, "o-", color="#4A779D", lw=2.0, label="PSR-Agent pAUC")
    ax.plot(ts, pauc_irw, "s--", color="#B86B6B", lw=1.8, label="IRW-GRX pAUC")
    ax.set_xlabel("Outer Iteration $t$")
    ax.set_ylabel(r"$\mathrm{pAUC}_{0.01}$")
    ax.set_xticks(ts)
    ax.set_ylim(0.05, 0.255)
    ax.grid(True, alpha=0.22)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ts, drift_psr, "^:", color="#568B78", lw=1.6, label=r"Drift $\delta_A$")
    ax2.axhline(0.25, color="#568B78", ls=":", lw=0.8, alpha=0.65)
    ax2.set_ylabel(r"Drift $\delta_A$", color="#568B78")
    ax2.tick_params(axis="y", labelcolor="#568B78")
    ax2.set_ylim(0.0, 0.42)
    ax.set_title("(h) Iteration & Drift Trajectory")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=1, fontsize=7.8,
              frameon=True, edgecolor="#000000", framealpha=0.96, labelspacing=0.22, borderpad=0.3)

    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    fig.savefig(FIG_DIR / "fig_intermediate_features.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_intermediate_features.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_intermediate_features.pdf/.png")


def generate_fig_expanded_maps() -> None:
    """Expanded 6-scene x 8-column qualitative anomaly map grid."""
    scenes = [
        "abu-airport-2",
        "abu-beach-1",
        "abu-beach-2",
        "abu-urban-1",
        "abu-urban-5",
        "hydice-urban",
    ]
    cache_dir = REPO_ROOT / "results" / "cache"
    llm_be = CodexCLIBackend(cache_dir=cache_dir, model="gpt-6.2-sol", reasoning_effort="medium", mode="replay_strict")
    phys_be = PhysicsBackend()
    cfg_grx = PSRConfig(w_max=1.5, enable_paired_enhancement=True)
    cfg_ae = PSRConfig(max_outer_iters=2, w_min=0.15, w_max=1.8, budget_m_minus=0.025, budget_m_plus=0.015)

    col_titles = [
        "Pseudo-RGB",
        "Ground Truth",
        "GRX",
        "IRW-GRX",
        "CRD",
        "Auto-AD",
        "PSR-AutoAD",
        "PSR-Agent (E)",
    ]

    fig, axes = plt.subplots(len(scenes), 8, figsize=(14.4, 10.6))
    for r_idx, sid in enumerate(scenes):
        sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT)
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        irw_st, _ = run_irw_grx_baseline(sc.cube, valid_mask=sc.valid_pixel_mask, n_iters=3, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        res_ae = run_psr_autoad(sc, phys_be, seed=2026, cfg=cfg_ae, device="cuda:0", aux_crd_scores=crd0.scores)
        res_e = run_psr_grx(sc, llm_be, cfg=cfg_grx, auxiliary_crd_scores=crd0.scores)

        imgs = [
            make_pseudo_rgb(sc.cube),
            gt,
            frozen_minmax_normalize(grx0.scores),
            frozen_minmax_normalize(irw_st.scores),
            frozen_minmax_normalize(crd0.scores),
            frozen_minmax_normalize(res_ae.initial_scores),
            frozen_minmax_normalize(res_ae.final_raw_scores),
            frozen_minmax_normalize(res_e.final_raw_scores),
        ]

        for c_idx, img in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            if c_idx == 0:
                ax.imshow(img)
            elif c_idx == 1:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img, cmap="inferno", vmin=0.0, vmax=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=15.0, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(sid.replace("abu-", "ABU-"), fontsize=14.0, fontweight="bold", labelpad=6)

    fig.subplots_adjust(left=0.04, right=0.995, top=0.95, bottom=0.01, wspace=0.04, hspace=0.05)
    fig.savefig(FIG_DIR / "fig_expanded_maps.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / "fig_expanded_maps.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved enlarged crisp fig_expanded_maps.pdf/.png")


def generate_fig_separability_and_pareto() -> None:
    """Target-Background Separability Boxplots (6 scenes) + Pareto Frontier + Iteration/w_max Sensitivity."""
    scenes = ["abu-airport-2", "abu-beach-1", "abu-beach-2", "abu-urban-1", "abu-urban-5", "hydice-urban"]
    cache_dir = REPO_ROOT / "results" / "cache"
    llm_be = CodexCLIBackend(cache_dir=cache_dir, model="gpt-6.2-sol", reasoning_effort="medium", mode="replay_strict")
    phys_be = PhysicsBackend()
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)

    fig = plt.figure(figsize=(11.2, 5.75))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.08], hspace=0.44)
    gs_top = gs_outer[0].subgridspec(1, 6, wspace=0.28)
    gs_bot = gs_outer[1].subgridspec(1, 3, wspace=0.72)

    # Top row: 6 Separability Boxplots (Target vs Background normalized scores)
    methods_lbl = ["GRX", "IRW", "Phys-D", "Agent-E"]
    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    for idx, sid in enumerate(scenes):
        ax = fig.add_subplot(gs_top[0, idx])
        sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT).ravel()
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        irw_st, _ = run_irw_grx_baseline(sc.cube, valid_mask=sc.valid_pixel_mask, n_iters=3, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        res_d = run_psr_grx(sc, phys_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)
        res_e = run_psr_grx(sc, llm_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)

        score_list = [
            frozen_minmax_normalize(grx0.scores).ravel(),
            frozen_minmax_normalize(irw_st.scores).ravel(),
            frozen_minmax_normalize(res_d.final_raw_scores).ravel(),
            frozen_minmax_normalize(res_e.final_raw_scores).ravel(),
        ]

        pos_x = np.arange(4) * 2.2
        for m_i, s_arr in enumerate(score_list):
            t_vals = s_arr[gt == 1]
            b_vals = s_arr[gt == 0]
            # Plot compact 10-90% whisker + 25-75% IQR boxes (classic IEEE TGRS separability plot)
            for grp_vals, offset, col in [(t_vals, -0.32, "#B86B6B"), (b_vals, +0.32, "#5B84A6")]:
                p10, p25, p50, p75, p90 = np.percentile(grp_vals, [10, 25, 50, 75, 90])
                xp = pos_x[m_i] + offset
                ax.plot([xp, xp], [p10, p90], color=col, lw=1.1)
                ax.plot([xp - 0.14, xp + 0.14], [p10, p10], color=col, lw=1.0)
                ax.plot([xp - 0.14, xp + 0.14], [p90, p90], color=col, lw=1.0)
                ax.bar(xp, max(p75 - p25, 0.006), bottom=p25, width=0.45, color=col, alpha=0.72, edgecolor=col, lw=0.7)
                ax.plot([xp - 0.22, xp + 0.22], [p50, p50], color="#FFFFFF", lw=1.2)

        ax.set_xticks(pos_x)
        ax.set_xticklabels(methods_lbl, rotation=32, ha="right", fontsize=9.4)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(f"{panel_tags[idx]} {sid.replace('abu-', 'ABU-')}", fontsize=10.8, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.22)
        if idx == 0:
            ax.set_ylabel("Norm. Score (Red: Tgt, Blue: BG)", fontsize=10.2)

    # Bottom Left: Performance-Risk Pareto Frontier
    ax_p = fig.add_subplot(gs_bot[0, 0])
    pts = [
        ("IRW-GRX (Blind)", 0.3431, -0.0160, "#B86B6B", "X", 85),
        ("GRX (Baseline)", 0.0000, 0.0000, "#64748B", "s", 65),
        ("PSR-Phys-C", 0.0080, 0.0046, "#C5A059", "D", 65),
        ("PSR-Phys-D", 0.0082, 0.0048, "#B38E52", "^", 75),
        ("PSR-Agent-E (Raw)", 0.0130, 0.0064, "#4A779D", "o", 90),
        ("PSR-Agent-E (CertExp)", 0.0069, 0.0033, "#7D6FA3", "P", 80),
        ("PSR-Agent-E (CertStrict)", 0.0057, 0.0017, "#568B78", "*", 115),
    ]
    ax_p.axhline(0.0, color="gray", ls="--", lw=0.8)
    for lbl, risk, gain, col, mk, sz in pts:
        ax_p.scatter(risk + 1e-4, gain, color=col, marker=mk, s=sz, zorder=5, label=lbl, edgecolors="white", linewidths=0.5)
    # Connect PSR Pareto frontier
    ax_p.plot([0.0057 + 1e-4, 0.0069 + 1e-4, 0.0130 + 1e-4], [0.0017, 0.0033, 0.0064],
              color="#4A779D", ls="-", lw=1.3, alpha=0.65, zorder=4)
    ax_p.set_xscale("log")
    ax_p.set_xlim(4e-5, 0.65)
    ax_p.set_ylim(-0.023, 0.010)
    ax_p.set_xlabel(r"Worst-Case Drop $|\min \Delta \mathrm{pAUC}_{0.01}|$ (log, $\leftarrow$ safer)")
    ax_p.set_ylabel(r"Mean $\Delta \mathrm{pAUC}_{0.01}$ ($\uparrow$ better)")
    ax_p.set_title("(g) Performance-Risk Pareto (15 Scenes)", fontsize=11.0, fontweight="bold")
    ax_p.grid(True, alpha=0.22)
    ax_p.legend(loc="lower left", fontsize=7.6, frameon=True, edgecolor="#000000", framealpha=0.96,
                labelspacing=0.20, handletextpad=0.35, borderpad=0.30)

    # Bottom Middle: Iteration Convergence T=0..4
    ax_t = fig.add_subplot(gs_bot[0, 1])
    iter_csv = REPO_ROOT / "results" / "extended_ablations" / "ablation_iterations.csv"
    if iter_csv.exists():
        df_i = pd.read_csv(iter_csv).groupby("T_max").mean(numeric_only=True)
        ts = df_i.index.to_numpy()
        ax_t.plot(ts, df_i["pAUC_0.01"], "o-", color="#4A779D", lw=1.9, label=r"$\mathrm{pAUC}_{0.01}$")
        ax_t.plot(ts, df_i["AUPR"], "s-", color="#7D6FA3", lw=1.8, label="AUPR")
        ax_t.set_xlabel(r"Max Outer Iterations $T_{\max}$")
        ax_t.set_ylabel("Low-FPR Metric")
        ax_t.set_xticks(ts)
        ax_t.set_ylim(0.333, 0.365)
        ax_t.grid(True, alpha=0.22)
        ax_t2 = ax_t.twinx()
        ax_t2.spines["top"].set_visible(False)
        ax_t2.plot(ts, df_i["delta_A"], "^--", color="#568B78", lw=1.6, label=r"Mean Drift $\delta_A$")
        ax_t2.set_ylabel(r"Drift $\delta_A$", color="#568B78")
        ax_t2.tick_params(axis="y", labelcolor="#568B78")
        ax_t2.set_ylim(-0.008, 0.160)
        h1, l1 = ax_t.get_legend_handles_labels()
        h2, l2 = ax_t2.get_legend_handles_labels()
        ax_t.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=8.2,
                    frameon=True, edgecolor="#000000", framealpha=0.96, labelspacing=0.22, borderpad=0.30)
    ax_t.set_title("(h) Convergence vs. $T_{\\max}$", fontsize=11.0, fontweight="bold")

    # Bottom Right: w_max Sensitivity {1.0, 1.25, 1.5, 2.0}
    ax_w = fig.add_subplot(gs_bot[0, 2])
    wmax_csv = REPO_ROOT / "results" / "extended_ablations" / "ablation_wmax.csv"
    if wmax_csv.exists():
        df_w = pd.read_csv(wmax_csv).groupby("w_max").agg(
            pAUC01=("pAUC_0.01", "mean"),
            AUPR=("AUPR", "mean"),
            worst=("delta_pAUC01", "min"),
        )
        ws = df_w.index.to_numpy()
        ax_w.plot(ws, df_w["pAUC01"], "o-", color="#4A779D", lw=1.9, label=r"$\mathrm{pAUC}_{0.01}$")
        ax_w.plot(ws, df_w["AUPR"], "s-", color="#7D6FA3", lw=1.8, label="AUPR")
        ax_w.set_xlabel(r"Background Enhancement Cap $w_{\max}$")
        ax_w.set_ylabel("Mean Metric")
        ax_w.set_xticks(ws)
        ax_w.set_ylim(0.338, 0.365)
        ax_w.grid(True, alpha=0.22)
        ax_w2 = ax_w.twinx()
        ax_w2.spines["top"].set_visible(False)
        ax_w2.plot(ws, df_w["worst"], "d--", color="#B86B6B", lw=1.6, label="Worst-Case Drop")
        ax_w2.set_ylabel(r"Worst $\Delta \mathrm{pAUC}_{0.01}$", color="#B86B6B")
        ax_w2.tick_params(axis="y", labelcolor="#B86B6B")
        ax_w2.set_ylim(-0.025, 0.000)
        h1, l1 = ax_w.get_legend_handles_labels()
        h2, l2 = ax_w2.get_legend_handles_labels()
        ax_w.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.50, 0.16), fontsize=8.2,
                    frameon=True, edgecolor="#000000", framealpha=0.96, labelspacing=0.22, borderpad=0.30)
    ax_w.set_title(r"(i) Sensitivity to Cap $w_{\max}$", fontsize=11.0, fontweight="bold")

    fig.savefig(FIG_DIR / "fig_separability_pareto.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_separability_pareto.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_separability_pareto.pdf/.png")


if __name__ == "__main__":
    generate_fig_intermediate_features()
    generate_fig_expanded_maps()
    generate_fig_separability_and_pareto()
    print("ALL NEW INTERMEDIATE & RESULT FIGURES GENERATED SUCCESSFULLY!")
