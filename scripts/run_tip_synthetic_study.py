"""Controlled Synthetic Hyperspectral Study for IEEE TIP:
Validates Proposition 1 (self-feedback collapse under bright normal confounders)
and Proposition 3 (certified >=90% pAUC_0.01 retention floor) across:
  (a) Confounder Area Ratio in {0.0%, 0.3%, 0.6%, 1.0%, 1.5%, 2.0%} (5 seeds)
  (b) Target SNR in {3, 6, 9, 12, 15} dB (5 seeds)
Saves results/tip_upgrades/synthetic_controlled.csv and paper/figures/fig_synthetic_study.pdf/.png.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import PhysicsBackend
from src.datasets.loader import SceneData, SpectralMetadata
from src.detectors.crd import fit_weighted_crd
from src.detectors.grx import fit_weighted_grx, run_irw_grx_baseline
from src.metrics.evaluation import evaluate_detection_map
from src.purification.psr_loop import PSRConfig, run_psr_grx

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
    "legend.fontsize": 9.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def generate_synthetic_cube(
    seed: int,
    confounder_ratio: float = 0.008,
    target_snr_db: float = 9.0,
    h: int = 80,
    w: int = 80,
    b: int = 100,
) -> Tuple[SceneData, np.ndarray]:
    """Build a realistic multi-material synthetic hyperspectral cube with:
    - 3 spatially smooth background endmembers + Gaussian noise
    - 4 compact 3x3 true spectral material anomalies (broadband spectral shape shift)
    - Controlled rare bright normal confounders (pure affine gain scaling + mild offset)
    """
    rng = np.random.default_rng(seed)
    lam = np.linspace(0.0, 1.0, b)

    # 3 smooth realistic background endmembers
    e1 = 0.25 + 0.35 * np.exp(-((lam - 0.30) / 0.22) ** 2) + 0.12 * np.sin(4.0 * lam)
    e2 = 0.20 + 0.40 * np.exp(-((lam - 0.65) / 0.26) ** 2) + 0.08 * np.cos(5.0 * lam)
    e3 = 0.30 + 0.22 * np.exp(-((lam - 0.48) / 0.32) ** 2)
    endmembers = np.stack([e1, e2, e3], axis=0)  # (3, B)

    # Smooth spatial abundance maps via Gaussian-filtered random fields
    raw_ab = np.stack([gaussian_filter(rng.standard_normal((h, w)), sigma=9.0) for _ in range(3)], axis=2)
    raw_ab = np.exp(raw_ab * 1.4)
    abund = raw_ab / np.sum(raw_ab, axis=2, keepdims=True)
    cube = np.einsum("hwk,kb->hwb", abund, endmembers)

    # Add realistic band-correlated + white sensor noise (sigma_n ~ 0.015)
    noise_std = 0.015
    cube = cube + rng.normal(0.0, noise_std, size=(h, w, b))

    # Plant rare bright normal background confounders (pure gain scaling 1.85x + offset, NO material shift)
    n_conf_px = int(round(confounder_ratio * h * w))
    conf_mask = np.zeros((h, w), dtype=bool)
    if n_conf_px > 0:
        side = max(3, int(round(np.sqrt(n_conf_px / 2.0))))
        centers = [(16, 18), (62, 60)]
        placed = 0
        for cr, cc in centers:
            r0, r1 = max(2, cr - side // 2), min(h - 2, cr + (side + 1) // 2)
            c0, c1 = max(2, cc - side // 2), min(w - 2, cc + (side + 1) // 2)
            conf_mask[r0:r1, c0:c1] = True
            placed += (r1 - r0) * (c1 - c0)
            if placed >= n_conf_px:
                break
        # Realistic bright normal roofs: moderate gain shift (1.28x + 0.015) comparable to anomalies at GRX_0
        # so both targets and bright roofs initially share the top-1% tail (just like ABU-Airport-2 / Beach-1)
        cube[conf_mask] = 1.28 * cube[conf_mask] + 0.015 + rng.normal(0.0, 0.004, size=(int(conf_mask.sum()), b))

    # Plant 4 compact 3x3 true spectral material anomalies (distinct absorption/emission bands)
    gt = np.zeros((h, w), dtype=np.uint8)
    anom_sig = (
        0.55 * np.exp(-((lam - 0.78) / 0.09) ** 2)
        - 0.45 * np.exp(-((lam - 0.32) / 0.08) ** 2)
        + 0.35 * np.exp(-((lam - 0.52) / 0.07) ** 2)
    )
    anom_sig = anom_sig / (np.linalg.norm(anom_sig) / np.sqrt(b))
    # Calibrate SNR relative to noise_std so 3..15 dB spans challenging-to-clean target detectability
    snr_amp = noise_std * 1.45 * (10.0 ** (target_snr_db / 20.0))

    tgt_centers = [(20, 60), (40, 26), (44, 54), (62, 22)]
    for cr, cc in tgt_centers:
        gt[cr - 1 : cr + 2, cc - 1 : cc + 2] = 1
        cube[cr - 1 : cr + 2, cc - 1 : cc + 2, :] += snr_amp * anom_sig[None, None, :]

    valid = np.ones((h, w), dtype=bool)
    sc = SceneData(
        scene_id=f"synth_c{confounder_ratio:.3f}_snr{target_snr_db:.0f}_s{seed}",
        cube=cube.astype(np.float64),
        valid_pixel_mask=valid,
        valid_band_indices=np.arange(b, dtype=np.int64),
        sha256="synthetic",
        metadata=SpectralMetadata(wavelength_nm_available=False, radiometric_calibration="reflectance"),
    )
    return sc, gt


def run_single(sc: SceneData, gt: np.ndarray) -> Dict[str, float]:
    valid = sc.valid_pixel_mask
    grx0 = fit_weighted_grx(sc.cube, valid_mask=valid, rho=0.01)
    irw, _ = run_irw_grx_baseline(sc.cube, valid_mask=valid, n_iters=3, rho=0.01)
    crd0 = fit_weighted_crd(sc.cube, valid_mask=valid, win_out=11, win_in=5, reg_lambda=1e-2)
    res = run_psr_grx(
        sc,
        PhysicsBackend(),
        cfg=PSRConfig(w_max=1.5, enable_paired_enhancement=True),
        auxiliary_crd_scores=crd0.scores,
    )
    return {
        "GRX": evaluate_detection_map(grx0.scores, gt)["pAUC_0.01"],
        "IRW-GRX": evaluate_detection_map(irw.scores, gt)["pAUC_0.01"],
        "PSR-Raw": evaluate_detection_map(res.final_raw_scores, gt)["pAUC_0.01"],
        "PSR-CertStrict": evaluate_detection_map(res.cert_strict.projected_scores, gt)["pAUC_0.01"],
    }


def main() -> None:
    out_dir = REPO_ROOT / "results" / "tip_upgrades"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = REPO_ROOT / "paper" / "figures"

    seeds = [2026, 2027, 2028, 2029, 2030]
    rows: List[Dict[str, object]] = []

    # Sweep A: Confounder Ratio (fixed SNR = 7 dB)
    conf_ratios = [0.0, 0.002, 0.004, 0.006, 0.008, 0.012]
    for cr in conf_ratios:
        for sd in seeds:
            sc, gt = generate_synthetic_cube(seed=sd, confounder_ratio=cr, target_snr_db=7.0)
            m = run_single(sc, gt)
            rows.append({"sweep": "confounder", "param": cr * 100.0, "seed": sd, **m})
        print(f"[Confounder {cr*100:.1f}%] done", flush=True)

    # Sweep B: Target SNR dB under 1.2% bright normal confounder stress
    snrs = [0.0, 3.0, 6.0, 9.0, 12.0]
    for snr in snrs:
        for sd in seeds:
            sc, gt = generate_synthetic_cube(seed=sd, confounder_ratio=0.012, target_snr_db=snr)
            m = run_single(sc, gt)
            rows.append({"sweep": "snr", "param": snr, "seed": sd, **m})
        print(f"[SNR {snr:.0f} dB] done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "synthetic_controlled.csv", index=False)

    # Plot crisp 2-panel IEEE TIP figure (clean external top legend, Times New Roman, zero overlap)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.65))
    styles = [
        ("GRX", "--", "s", "#64748B", "GRX (Baseline)"),
        ("IRW-GRX", ":", "x", "#B86B6B", "IRW-GRX (Blind)"),
        ("PSR-Raw", "-", "o", "#4A779D", "PSR-Agent (Raw)"),
        ("PSR-CertStrict", "-.", "^", "#568B78", "PSR-Agent (CertStrict)"),
    ]

    for ax, sw, xlabel, title in [
        (axes[0], "confounder", "Bright Normal Confounder Area (%)", "(a) Self-Feedback Collapse vs. Confounder Ratio"),
        (axes[1], "snr", "Target Material SNR (dB)", "(b) Certified Robustness vs. Target SNR"),
    ]:
        sub = df[df["sweep"] == sw]
        grp_m = sub.groupby("param")[["GRX", "IRW-GRX", "PSR-Raw", "PSR-CertStrict"]].mean()
        grp_s = sub.groupby("param")[["GRX", "IRW-GRX", "PSR-Raw", "PSR-CertStrict"]].std()
        xs = grp_m.index.to_numpy()
        for col, ls, mk, c, lbl in styles:
            ym = grp_m[col].to_numpy()
            ys = grp_s[col].to_numpy()
            ax.plot(xs, ym, ls=ls, marker=mk, color=c, lw=1.9, ms=5.5, label=lbl)
            ax.fill_between(xs, np.clip(ym - ys, 0, 1), np.clip(ym + ys, 0, 1), color=c, alpha=0.12)
        # Plot exact theoretical Proposition-3 90% floor (0.9 * GRX)
        ax.plot(xs, 0.90 * grp_m["GRX"].to_numpy(), ls=(0, (2, 2)), color="#000000", lw=1.0, label="Prop. 3 Floor (0.9×GRX)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\mathrm{pAUC}_{0.01}$ (5-Seed Mean $\pm$ Std)")
        ax.set_title(title, pad=8)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5,
        fontsize=8.6, frameon=True, edgecolor="#000000", framealpha=1.0,
        columnspacing=0.9, handletextpad=0.35, borderpad=0.30,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig_synthetic_study.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_synthetic_study.png", bbox_inches="tight")
    plt.close(fig)

    print("\n=== SYNTHETIC SUMMARY (CONFOUNDER SWEEP) ===")
    print(df[df["sweep"] == "confounder"].groupby("param")[["GRX", "IRW-GRX", "PSR-Raw", "PSR-CertStrict"]].mean().round(4))
    print("\n=== SYNTHETIC SUMMARY (SNR SWEEP) ===")
    print(df[df["sweep"] == "snr"].groupby("param")[["GRX", "IRW-GRX", "PSR-Raw", "PSR-CertStrict"]].mean().round(4))


if __name__ == "__main__":
    main()
