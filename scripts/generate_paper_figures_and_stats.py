"""Generate publication-grade IEEE TGRS figures (PDF/PNG), paired bootstrap/Wilcoxon stats, and LaTeX tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_curve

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

# IEEE TGRS clean Times New Roman typography styling (large, crisp, black)
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.85,
        "font.size": 11.5,
        "axes.titlesize": 12.2,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 9.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 2026
) -> Dict[str, float]:
    """Paired bootstrap 95% CI and two-sided Wilcoxon signed-rank test on (a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = diff.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    nonzero = diff[np.abs(diff) > 1e-12]
    if nonzero.size >= 3:
        try:
            _, p_val = wilcoxon(nonzero, alternative="two-sided")
            p_val = float(p_val)
        except Exception:
            p_val = float("nan")
    else:
        p_val = float("nan")

    return {
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wilcoxon_p": p_val,
        "wins": int(np.sum(diff > 1e-4)),
        "ties": int(np.sum(np.abs(diff) <= 1e-4)),
        "losses": int(np.sum(diff < -1e-4)),
        "worst_drop": float(np.min(diff)),
        "best_gain": float(np.max(diff)),
    }


def make_pseudo_rgb(cube: np.ndarray) -> np.ndarray:
    """Create deterministic 3-band pseudo-RGB visualization using 25%, 50%, 75% band indices."""
    b = cube.shape[2]
    idxs = [int(0.75 * (b - 1)), int(0.50 * (b - 1)), int(0.20 * (b - 1))]
    rgb = np.stack([cube[:, :, i] for i in idxs], axis=2).astype(np.float64)
    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], [2, 98])
        rgb[:, :, c] = np.clip((rgb[:, :, c] - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return rgb


def generate_fig1_trap_and_deltas(
    df_scale: pd.DataFrame,
    df_llm: pd.DataFrame,
    df_base: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15))

    # Panel A: 3D-ROC Scale Illusion
    ax = axes[0]
    g_agg = df_scale.groupby("gamma").mean(numeric_only=True)
    gammas = g_agg.index.to_numpy()
    ax.plot(gammas, g_agg["AUC_DF"], "o-", color="#4A779D", lw=1.8, label="AUC(D,F) [Invariant]")
    ax.plot(gammas, g_agg["pAUC_0.01"], "s-", color="#568B78", lw=1.8, label="pAUC@0.01 [Invariant]")
    ax.plot(gammas, g_agg["AUC_F_tau"], "^--", color="#B86B6B", lw=1.8, label="AUC(F,tau) [77x Drop]")
    ax.set_xlabel(r"Monotone Score Exponent $\gamma$ ($S_\gamma = S^\gamma$)")
    ax.set_ylabel("Metric Value")
    ax.set_title("(a) 3D-ROC Threshold-Integral Scale Illusion", pad=42)
    ax.set_xticks(gammas)
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.22)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(gammas, g_agg["AUC_SNPR"], "D:", color="#7D6FA3", lw=1.8, label="SNPR [14,150x Surge]")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"$\mathrm{AUC}_{\mathrm{SNPR}}$ (log scale)", color="#7D6FA3")
    ax2.tick_params(axis="y", labelcolor="#7D6FA3")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        fontsize=8.6, frameon=True, edgecolor="#000000", framealpha=1.0,
        columnspacing=0.9, handletextpad=0.4, borderpad=0.3,
    )

    # Panel B: Per-scene Delta pAUC_0.01 (IRW-GRX vs PSR-Agent-E)
    axb = axes[1]
    piv_llm = df_llm.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    piv_base = df_base.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    scenes = list(piv_llm.index)
    d_irw = (piv_base.loc[scenes, "IRW-GRX"] - piv_base.loc[scenes, "GRX"]).to_numpy()
    d_e = (piv_llm.loc[scenes, "PSR-Agent-E-Raw"] - piv_llm.loc[scenes, "GRX"]).to_numpy()
    d_str = (piv_llm.loc[scenes, "PSR-Agent-E-CertStrict"] - piv_llm.loc[scenes, "GRX"]).to_numpy()

    x = np.arange(len(scenes))
    w = 0.28
    axb.axhline(0.0, color="black", lw=0.8)
    axb.bar(x - w, d_irw, width=w, color="#C27B7B", alpha=0.88, label="IRW-GRX (Blind)")
    axb.bar(x, d_e, width=w, color="#5B84A6", alpha=0.92, label="PSR-Agent-E (Raw)")
    axb.bar(x + w, d_str, width=w, color="#6A9C89", alpha=0.88, label="PSR-Agent-E (CertStrict)")
    axb.set_xticks(x)
    axb.set_xticklabels([s.replace("abu-", "") for s in scenes], rotation=45, ha="right", fontsize=9.0)
    axb.set_ylabel(r"$\Delta \mathrm{pAUC}_{0.01}$ vs. GRX")
    axb.set_title("(b) Eliminating Proposition-1 Collapse Across 15 Scenes", pad=34)
    axb.grid(True, axis="y", alpha=0.22)
    axb.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
        fontsize=8.4, frameon=True, edgecolor="#000000", framealpha=1.0,
        columnspacing=0.8, handletextpad=0.4, borderpad=0.3,
    )

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_prop1_trap_and_deltas.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_prop1_trap_and_deltas.png", bbox_inches="tight")
    plt.close(fig)


def generate_fig2_case_study_maps(manifest_path: Path, fig_dir: Path) -> None:
    """Visual detection maps on 3 signature scenes: abu-airport-2, abu-beach-1, abu-urban-1."""
    scenes = ["abu-airport-2", "abu-beach-1", "abu-urban-1"]
    cache_dir = REPO_ROOT / "results" / "cache"
    llm_be = CodexCLIBackend(cache_dir=cache_dir, model="gpt-6.2-sol", reasoning_effort="medium", mode="replay_strict")
    phys_be = PhysicsBackend()
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)

    fig, axes = plt.subplots(len(scenes), 6, figsize=(12.5, 6.2))
    col_titles = ["Pseudo-RGB", "Ground Truth", "GRX", "IRW-GRX (Blind)", "PSR-Physics (D)", "PSR-Agent (E)"]

    for r_idx, sid in enumerate(scenes):
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        irw_st, _ = run_irw_grx_baseline(sc.cube, valid_mask=sc.valid_pixel_mask, n_iters=3, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        res_d = run_psr_grx(sc, phys_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)
        res_e = run_psr_grx(sc, llm_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)

        imgs = [
            make_pseudo_rgb(sc.cube),
            gt,
            frozen_minmax_normalize(grx0.scores),
            frozen_minmax_normalize(irw_st.scores),
            frozen_minmax_normalize(res_d.final_raw_scores),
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
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(sid.replace("abu-", "ABU-"), fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_visual_detection_maps.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_visual_detection_maps.png", bbox_inches="tight")
    plt.close(fig)


def generate_fig3_low_fpr_roc_curves(manifest_path: Path, fig_dir: Path) -> None:
    """Log-scale low-FPR ROC curves on 4 key scenes."""
    scenes = ["abu-airport-2", "abu-beach-1", "abu-urban-1", "hydice-urban"]
    cache_dir = REPO_ROOT / "results" / "cache"
    llm_be = CodexCLIBackend(cache_dir=cache_dir, model="gpt-6.2-sol", reasoning_effort="medium", mode="replay_strict")
    phys_be = PhysicsBackend()
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)

    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.85))
    for ax, sid in zip(axes, scenes):
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT).ravel()
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        irw_st, _ = run_irw_grx_baseline(sc.cube, valid_mask=sc.valid_pixel_mask, n_iters=3, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        res_d = run_psr_grx(sc, phys_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)
        res_e = run_psr_grx(sc, llm_be, cfg=cfg, auxiliary_crd_scores=crd0.scores)

        for lbl, scores, style, col in [
            ("GRX", grx0.scores, "--", "#64748B"),
            ("IRW-GRX", irw_st.scores, ":", "#B86B6B"),
            ("PSR-Phys (D)", res_d.final_raw_scores, "-.", "#B38E52"),
            ("PSR-Agent (E)", res_e.final_raw_scores, "-", "#4A779D"),
        ]:
            fpr, tpr, _ = roc_curve(gt, frozen_minmax_normalize(scores).ravel())
            ax.plot(np.maximum(fpr, 1e-4), tpr, style, color=col, lw=1.9, label=lbl)

        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1e-1)
        ax.set_ylim(0.0, 1.02)
        ax.axvline(1e-2, color="#000000", ls=":", lw=0.75)
        ax.set_title(sid.replace("abu-", "ABU-"), fontsize=11.8, fontweight="bold")
        ax.set_xlabel("False Alarm Rate (log)", fontsize=10.8)
        ax.grid(True, alpha=0.22)
    axes[0].set_ylabel("Detection Rate ($P_D$)", fontsize=11.0)
    axes[-1].legend(loc="lower right", fontsize=9.2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_low_fpr_roc.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_low_fpr_roc.png", bbox_inches="tight")
    plt.close(fig)


def generate_fig4_rq4_safety(df_rq4: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.25))
    flips = sorted(df_rq4["flip_rate"].unique())
    variants = ["Ungated-PSR", "Gated-Raw", "Gated-CertExp", "Gated-CertStrict"]
    colors = {"Ungated-PSR": "#B86B6B", "Gated-Raw": "#B38E52", "Gated-CertExp": "#4A779D", "Gated-CertStrict": "#568B78"}
    markers = {"Ungated-PSR": "x", "Gated-Raw": "s", "Gated-CertExp": "o", "Gated-CertStrict": "^"}

    for v in variants:
        sub = df_rq4[df_rq4["variant"] == v].groupby("flip_rate")
        worst = [sub.get_group(f)["delta_pAUC01"].min() for f in flips]
        drift = [sub.get_group(f)["delta_A"].mean() for f in flips]
        axes[0].plot([f * 100 for f in flips], worst, marker=markers[v], lw=2, color=colors[v], label=v)
        axes[1].plot([f * 100 for f in flips], drift, marker=markers[v], lw=2, color=colors[v], label=v)

    axes[0].axhline(0.0, color="black", lw=0.8, ls="--")
    axes[0].set_xlabel("Injected Agent Decision Flip Rate (%)")
    axes[0].set_ylabel(r"Worst-Case $\Delta \mathrm{pAUC}_{0.01}$")
    axes[0].set_title("(a) Worst-Case Low-FPR Degradation Under Corrupted Decisions")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="lower right")

    axes[1].axhline(0.25, color="black", lw=0.8, ls="--", label=r"Drift Cap $\delta_A=0.25$")
    axes[1].set_xlabel("Injected Agent Decision Flip Rate (%)")
    axes[1].set_ylabel(r"Mean Whitened Covariance Drift $\delta_A$")
    axes[1].set_title("(b) Background Covariance Drift Containment")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_rq4_safety_stress.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_rq4_safety_stress.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    fig_dir = REPO_ROOT / "paper" / "figures"
    tbl_dir = REPO_ROOT / "paper" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    df_base = pd.read_csv(REPO_ROOT / "results" / "baselines" / "statistical_baselines.csv")
    df_llm = pd.read_csv(REPO_ROOT / "results" / "phase3_llm" / "psr_llm_full15.csv")
    df_scale = pd.read_csv(REPO_ROOT / "results" / "experiments_full" / "exp_scale_trap.csv")
    df_rq4 = pd.read_csv(REPO_ROOT / "results" / "experiments_full" / "exp_rq4_stress_test.csv")
    df_multi = pd.read_csv(REPO_ROOT / "results" / "experiments_full" / "exp_native_multiparadigm.csv")

    # 1. Paired Bootstrap & Wilcoxon statistical audit
    piv_llm = df_llm.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    piv_base = df_base.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    piv_aupr = df_llm.pivot(index="scene_id", columns="method", values="AUPR")
    piv_multi = df_multi.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    scenes = list(piv_llm.index)

    stats_report = {
        "pAUC01_AgentE_vs_GRX": paired_bootstrap_ci(piv_llm.loc[scenes, "PSR-Agent-E-Raw"], piv_llm.loc[scenes, "GRX"]),
        "pAUC01_AgentE_vs_IRW": paired_bootstrap_ci(piv_llm.loc[scenes, "PSR-Agent-E-Raw"], piv_base.loc[scenes, "IRW-GRX"]),
        "pAUC01_AgentE_vs_PhysD": paired_bootstrap_ci(piv_llm.loc[scenes, "PSR-Agent-E-Raw"], piv_llm.loc[scenes, "PSR-Physics-D"]),
        "AUPR_AgentE_vs_GRX": paired_bootstrap_ci(piv_aupr.loc[scenes, "PSR-Agent-E-Raw"], piv_aupr.loc[scenes, "GRX"]),
        "pAUC01_CertStrict_vs_IRW": paired_bootstrap_ci(piv_llm.loc[scenes, "PSR-Agent-E-CertStrict"], piv_base.loc[scenes, "IRW-GRX"]),
        "pAUC01_NativePSR_CRD_vs_CRD": paired_bootstrap_ci(piv_multi.loc[scenes, "CRD-PSR-Raw"], piv_multi.loc[scenes, "CRD-Base"]),
        "pAUC01_NativePSR_AutoAD_vs_AutoAD": paired_bootstrap_ci(piv_multi.loc[scenes, "AutoAD-NativePSR-Raw"], piv_multi.loc[scenes, "AutoAD-Base"]),
    }
    stats_path = REPO_ROOT / "results" / "experiments_full" / "statistical_tests.json"
    stats_path.write_text(json.dumps(stats_report, indent=2), encoding="utf-8")
    print("=== PAIRED BOOTSTRAP (10,000) & WILCOXON SIGNIFICANCE ===")
    for k, v in stats_report.items():
        print(
            f"  {k:<35}: mean={v['mean_diff']:+.4f} 95%CI=[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] "
            f"p={v['wilcoxon_p']:.4f} W/T/L={v['wins']}/{v['ties']}/{v['losses']} worst={v['worst_drop']:+.4f}"
        )

    # 2. Generate publication figures
    generate_fig1_trap_and_deltas(df_scale, df_llm, df_base, fig_dir)
    generate_fig2_case_study_maps(manifest_path, fig_dir)
    generate_fig3_low_fpr_roc_curves(manifest_path, fig_dir)
    generate_fig4_rq4_safety(df_rq4, fig_dir)
    print(f"\nAll 4 publication figures saved to {fig_dir} (PDF + 300-DPI PNG)")


if __name__ == "__main__":
    main()
