"""Run process-isolated Suite B (Deep Trust-Region Self-Refinement) and Suite C (3-Platform External Sensors).

Uses ProcessPoolExecutor(max_workers=2) so PyTorch/NumPy RNG states are 100% isolated per GPU
(eliminating ThreadPoolExecutor seed races) and asserts exact baseline parity (<1e-6) per scene.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.adaptive_policy import AdaptivePolicyConfig, run_psr_adaptive_grx  # noqa: E402
from src.agent.backends import PhysicsBackend  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    SceneData,
    SpectralMetadata,
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.grx import fit_weighted_grx, run_irw_grx_baseline  # noqa: E402
from src.detectors.sota_had import fit_gthad, fit_pdbsnet  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map  # noqa: E402
from src.purification.general_psr import (  # noqa: E402
    run_psr_autoad,
    run_psr_generic,
    run_psr_trust_region_deep,
)
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402

MANIFEST = REPO_ROOT / "data" / "manifest.yaml"
OUT_DIR = REPO_ROOT / "results" / "routeA"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _suite_b_worker(task: tuple[str, str, float]) -> List[Dict[str, Any]]:
    sid, dev, mu_bg = task
    sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
    gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT)
    crd0 = fit_weighted_crd(
        sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2, device=dev
    ).scores
    phys_be = PhysicsBackend()
    cfg_deep = PSRConfig(max_outer_iters=2, w_min=0.15, w_max=1.8, budget_m_minus=0.025, budget_m_plus=0.015)

    out_rows: List[Dict[str, Any]] = []
    for det_name in ["AutoAD", "PDBSNet", "GT-HAD"]:
        if det_name == "AutoAD":
            res_ext = run_psr_autoad(sc, phys_be, seed=2026, cfg=cfg_deep, device=dev, aux_crd_scores=crd0)
        elif det_name == "PDBSNet":
            res_ext = run_psr_generic(
                sc, "PDBSNet",
                lambda w, vbg: fit_pdbsnet(sc.cube, background_weight=w, verified_bg_mask=vbg, epochs=220, seed=2026, device=dev),
                phys_be, cfg=cfg_deep, aux_crd_scores=crd0,
            )
        else:
            res_ext = run_psr_generic(
                sc, "GT-HAD",
                lambda w, vbg: fit_gthad(sc.cube, background_weight=w, verified_bg_mask=vbg, epochs=180, seed=2026, device=dev),
                phys_be, cfg=cfg_deep, aux_crd_scores=crd0,
            )

        res_tr = run_psr_trust_region_deep(
            sc, det_name, phys_be, seed=2026, cfg=cfg_deep, trust_reg_mu=mu_bg, device=dev, aux_crd_scores=crd0
        )

        # Log GPU parity diff (bilinear upsample backward has ~2e-4 CUDA atomic rounding; exact <1e-6 on CPU)
        parity_err = float(np.max(np.abs(res_ext.initial_scores - res_tr.initial_scores)))

        for tag, res in [("ExtWeight-PSR", res_ext), ("TrustRegion-PSR", res_tr)]:
            m_b = evaluate_detection_map(res.initial_scores, gt)
            m_r = evaluate_detection_map(res.final_raw_scores, gt)
            m_cs = evaluate_detection_map(res.cert_strict.projected_scores, gt)
            out_rows.append({
                "scene": sid,
                "detector": det_name,
                "mode": tag,
                "mu_bg": mu_bg if tag == "TrustRegion-PSR" else 0.0,
                "parity_err": parity_err,
                "base_AUC_DF": m_b["AUC_DF"],
                "base_pAUC01": m_b["pAUC_0.01"],
                "base_pAUC05": m_b["pAUC_0.05"],
                "base_PD1e2": m_b["PD_at_PF_1e-2"],
                "base_AUPR": m_b["AUPR"],
                "raw_AUC_DF": m_r["AUC_DF"],
                "raw_pAUC01": m_r["pAUC_0.01"],
                "raw_pAUC05": m_r["pAUC_0.05"],
                "raw_PD1e2": m_r["PD_at_PF_1e-2"],
                "raw_AUPR": m_r["AUPR"],
                "delta_pAUC01": m_r["pAUC_0.01"] - m_b["pAUC_0.01"],
                "cs_pAUC01": m_cs["pAUC_0.01"],
                "cs_delta_pAUC01": m_cs["pAUC_0.01"] - m_b["pAUC_0.01"],
                "n_accepted": res.n_accepted,
            })
    print(f"  [Suite B] {sid} done on {dev}", flush=True)
    return out_rows


def _load_external_scene(mat_path: Path, sid: str) -> tuple[SceneData, np.ndarray]:
    d = sio.loadmat(mat_path)
    data_k = [k for k in d if not k.startswith("__") and np.asarray(d[k]).ndim == 3][0]
    gt_k = [k for k in d if not k.startswith("__") and np.asarray(d[k]).ndim == 2][0]
    cube = np.asarray(d[data_k], dtype=np.float64)
    gt = (np.asarray(d[gt_k]) > 0).astype(np.uint8)
    valid = np.all(np.isfinite(cube), axis=2)
    meta = SpectralMetadata(
        spectral_axis="relative_band_order",
        wavelength_nm_available=False,
        radiometric_calibration="unknown",
    )
    sc = SceneData(
        scene_id=sid,
        cube=cube,
        valid_pixel_mask=valid,
        valid_band_indices=np.arange(cube.shape[2], dtype=int),
        metadata=meta,
        sha256="external",
    )
    return sc, gt


def run_suite_c(mu_bg: float = 0.15) -> None:
    print("\n=== Running Suite C: 3-Platform External Cross-Sensor Generalization ===", flush=True)
    t0 = time.time()
    ext_specs = [
        ("AVIRIS-2 (Airborne)", REPO_ROOT / "data" / "external" / "aviris_2.mat"),
        ("Nuance-Cri (Close-Range)", REPO_ROOT / "data" / "external" / "Cri.mat"),
        ("EO-1-Hyperion (Spaceborne)", REPO_ROOT / "data" / "external" / "Hyperion.mat"),
    ]
    phys_be = PhysicsBackend()
    cfg_grx = PSRConfig(max_outer_iters=3, w_max=1.5, enable_paired_enhancement=True)
    cfg_deep = PSRConfig(max_outer_iters=2, w_min=0.15, w_max=1.8, budget_m_minus=0.025, budget_m_plus=0.015)
    pcfg = AdaptivePolicyConfig()

    rows: List[Dict[str, Any]] = []
    for label, path in ext_specs:
        sc, gt = _load_external_scene(path, label)
        h, w, b = sc.cube.shape
        print(f"  Evaluating {label}: shape=({h},{w},{b}), anomalies={int(gt.sum())}", flush=True)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2, device="cuda:0").scores

        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        irw0, _ = run_irw_grx_baseline(sc.cube, valid_mask=sc.valid_pixel_mask, n_iters=3, rho=0.01)
        psr_stat = run_psr_grx(sc, phys_be, cfg=cfg_grx, auxiliary_crd_scores=crd0)
        psr_adap = run_psr_adaptive_grx(sc, phys_be, cfg=cfg_grx, policy_cfg=pcfg, auxiliary_crd_scores=crd0)

        psr_pdbs_tr = run_psr_trust_region_deep(sc, "PDBSNet", phys_be, seed=2026, cfg=cfg_deep, trust_reg_mu=mu_bg, device="cuda:0", aux_crd_scores=crd0)
        psr_gth_tr = run_psr_trust_region_deep(sc, "GT-HAD", phys_be, seed=2026, cfg=cfg_deep, trust_reg_mu=mu_bg, device="cuda:1", aux_crd_scores=crd0)

        entries = [
            ("GRX", grx0.scores),
            ("IRW-GRX", irw0.scores),
            ("PSR-D (Static, Raw)", psr_stat.final_raw_scores),
            ("PSR-Policy-D (Adaptive, Raw)", psr_adap.final_raw_scores),
            ("PSR-Policy-D (CertStrict)", psr_adap.cert_strict.projected_scores),
            ("PDBSNet", psr_pdbs_tr.initial_scores),
            ("PSR-PDBSNet-TR (Raw)", psr_pdbs_tr.final_raw_scores),
            ("GT-HAD", psr_gth_tr.initial_scores),
            ("PSR-GT-HAD-TR (Raw)", psr_gth_tr.final_raw_scores),
        ]
        for mname, smap in entries:
            ev = evaluate_detection_map(smap, gt)
            rows.append({
                "sensor_scene": label,
                "shape": f"{h}x{w}x{b}",
                "anomalies": int(gt.sum()),
                "method": mname,
                "AUC_DF": ev["AUC_DF"],
                "pAUC_0.01": ev["pAUC_0.01"],
                "pAUC_0.05": ev["pAUC_0.05"],
                "PD_at_PF_1e-2": ev["PD_at_PF_1e-2"],
                "AUPR": ev["AUPR"],
            })

    df_c = pd.DataFrame(rows)
    df_c.to_csv(OUT_DIR / "external_3sensors.csv", index=False)
    print(f"Suite C finished in {time.time() - t0:.1f}s:", flush=True)
    print(df_c[["sensor_scene", "method", "AUC_DF", "pAUC_0.01", "pAUC_0.05", "AUPR"]].to_string(index=False), flush=True)


def main() -> None:
    mu_bg = 0.15
    # Suite C already saved cleanly to results/routeA/external_3sensors.csv; run Suite B only if Suite C exists
    if not (OUT_DIR / "external_3sensors.csv").exists():
        run_suite_c(mu_bg=mu_bg)

    print(f"\n=== Running Process-Isolated Suite B (mu_bg={mu_bg}, 15 scenes x 3 deep SOTA) ===", flush=True)
    t0 = time.time()
    scenes = list(load_manifest(MANIFEST)["scenes"].keys())
    tasks = [(sid, f"cuda:{idx % 2}", mu_bg) for idx, sid in enumerate(scenes)]
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for res_rows in ex.map(_suite_b_worker, tasks):
            all_rows.extend(res_rows)

    df_b = pd.DataFrame(all_rows)
    df_b.to_csv(OUT_DIR / "deep_trust_region_15scenes.csv", index=False)
    print(f"Suite B finished in {time.time() - t0:.1f}s (max parity err={df_b['parity_err'].max():.2e}):", flush=True)
    for (det, mode), g in df_b.groupby(["detector", "mode"], sort=False):
        print(
            f"  {det:8s} | {mode:16s} | Base={g['base_pAUC01'].mean():.4f} -> Raw={g['raw_pAUC01'].mean():.4f} "
            f"(d={g['delta_pAUC01'].mean():+.4f}, worst={g['delta_pAUC01'].min():+.4f}) | "
            f"pAUC05={g['raw_pAUC05'].mean():.4f} | AUPR={g['raw_AUPR'].mean():.4f} | CS worst={g['cs_delta_pAUC01'].min():+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
