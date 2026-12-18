"""Run 15-scene SOTA HAD comparison (LSMAD, KIFD, GAED, LRR-Net, PDBSNet, GT-HAD)
plus native closed-loop PSR-Agent integration on recent SOTA (PSR-PDBSNet, PSR-GT-HAD).
Saves full per-scene results to results/sota_benchmarks/sota_15scenes.csv.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import PhysicsBackend
from src.datasets.loader import load_gt_for_evaluation, load_manifest, load_scene_for_inference
from src.detectors.crd import fit_weighted_crd
from src.detectors.grx import fit_weighted_grx
from src.detectors.sota_had import (
    fit_gaed,
    fit_gthad,
    fit_kifd,
    fit_lrrnet,
    fit_lsmad,
    fit_pdbsnet,
)
from src.metrics.evaluation import evaluate_detection_map
from src.purification.general_psr import run_psr_generic
from src.purification.psr_loop import PSRConfig
from scripts.generate_paper_figures_and_stats import paired_bootstrap_ci


def verify_weight_equivalence(manifest_path: Path) -> None:
    """Assert weight=None == weight=ones (<1e-6) for all PSR-capable SOTA deep detectors."""
    sc = load_scene_for_inference("abu-airport-2", manifest_path, REPO_ROOT)
    ones = np.ones(sc.cube.shape[:2], dtype=np.float64)
    for name, fn in [
        ("GAED", lambda w: fit_gaed(sc.cube, background_weight=w, epochs=20, device="cuda:0")),
        ("PDBSNet", lambda w: fit_pdbsnet(sc.cube, background_weight=w, epochs=20, device="cuda:0")),
        ("GT-HAD", lambda w: fit_gthad(sc.cube, background_weight=w, epochs=20, device="cuda:1")),
    ]:
        s_none = fn(None)
        s_ones = fn(ones)
        diff = float(np.max(np.abs(s_none - s_ones)))
        assert diff < 1e-6, f"{name} failed weight=None==ones parity: max_diff={diff}"
        print(f"  [PASS] {name} weight=None == weight=ones parity (max_diff={diff:.2e})")


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    out_dir = REPO_ROOT / "results" / "sota_benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Verifying weight=None == weight=ones parity ===")
    verify_weight_equivalence(manifest_path)

    manifest = load_manifest(manifest_path)
    scenes = list(manifest["scenes"].keys()) if isinstance(manifest["scenes"], dict) else [s["scene_id"] for s in manifest["scenes"]]
    backend = PhysicsBackend()
    psr_cfg = PSRConfig(
        max_outer_iters=2,
        w_min=0.10,
        w_max=1.80,
        budget_m_minus=0.025,
        budget_m_plus=0.015,
        enable_paired_enhancement=True,
    )

    rows: List[Dict[str, object]] = []
    t_all = time.perf_counter()

    for idx, sid in enumerate(scenes, 1):
        t0 = time.perf_counter()
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)
        valid = sc.valid_pixel_mask

        grx0 = fit_weighted_grx(sc.cube, valid_mask=valid, rho=0.01).scores
        crd0 = fit_weighted_crd(sc.cube, valid_mask=valid, win_out=11, win_in=5, reg_lambda=1e-2).scores

        def _rec(method: str, scores: np.ndarray, runtime_s: float, n_acc: int = 0, n_rb: int = 0) -> None:
            m = evaluate_detection_map(scores, gt)
            rows.append({
                "scene_id": sid,
                "method": method,
                "AUC_DF": m["AUC_DF"],
                "pAUC_0.01": m["pAUC_0.01"],
                "pAUC_0.05": m["pAUC_0.05"],
                "PD_at_1e-2": m["PD_at_PF_1e-2"],
                "AUPR": m["AUPR"],
                "AUC_F_tau": m["AUC_F_tau"],
                "runtime_s": runtime_s,
                "n_accepted": n_acc,
                "n_rollbacks": n_rb,
            })

        # 1. LSMAD (TGRS 2016)
        ts = time.perf_counter()
        s_lsmad = fit_lsmad(sc.cube, valid_mask=valid)
        _rec("LSMAD", s_lsmad, time.perf_counter() - ts)

        # 2. KIFD (TGRS 2020)
        ts = time.perf_counter()
        s_kifd = fit_kifd(sc.cube, valid_mask=valid)
        _rec("KIFD", s_kifd, time.perf_counter() - ts)

        # 3. GAED (TGRS 2022)
        ts = time.perf_counter()
        s_gaed = fit_gaed(sc.cube, device="cuda:0")
        _rec("GAED", s_gaed, time.perf_counter() - ts)

        # 4. LRR-Net (TGRS 2023)
        ts = time.perf_counter()
        s_lrr = fit_lrrnet(sc.cube, device="cuda:1")
        _rec("LRR-Net", s_lrr, time.perf_counter() - ts)

        # 5. PDBSNet (TGRS 2023) + Native PSR-PDBSNet
        ts = time.perf_counter()
        res_pdbs = run_psr_generic(
            sc,
            detector_name="PDBSNet",
            detector_fn=lambda w, vbg: fit_pdbsnet(sc.cube, background_weight=w, verified_bg_mask=vbg, device="cuda:0"),
            backend=backend,
            cfg=psr_cfg,
            aux_grx_scores=grx0,
            aux_crd_scores=crd0,
        )
        dt_pdbs = time.perf_counter() - ts
        _rec("PDBSNet", res_pdbs.initial_scores, dt_pdbs / max(1, 1 + res_pdbs.n_accepted + res_pdbs.n_rollbacks))
        _rec("PSR-PDBSNet", res_pdbs.final_raw_scores, dt_pdbs, res_pdbs.n_accepted, res_pdbs.n_rollbacks)

        # 6. GT-HAD (TNNLS 2025) + Native PSR-GT-HAD
        ts = time.perf_counter()
        res_gt = run_psr_generic(
            sc,
            detector_name="GT-HAD",
            detector_fn=lambda w, vbg: fit_gthad(sc.cube, background_weight=w, verified_bg_mask=vbg, device="cuda:1"),
            backend=backend,
            cfg=psr_cfg,
            aux_grx_scores=grx0,
            aux_crd_scores=crd0,
        )
        dt_gt = time.perf_counter() - ts
        _rec("GT-HAD", res_gt.initial_scores, dt_gt / max(1, 1 + res_gt.n_accepted + res_gt.n_rollbacks))
        _rec("PSR-GT-HAD", res_gt.final_raw_scores, dt_gt, res_gt.n_accepted, res_gt.n_rollbacks)

        m_p0 = evaluate_detection_map(res_pdbs.initial_scores, gt)["pAUC_0.01"]
        m_p1 = evaluate_detection_map(res_pdbs.final_raw_scores, gt)["pAUC_0.01"]
        m_g0 = evaluate_detection_map(res_gt.initial_scores, gt)["pAUC_0.01"]
        m_g1 = evaluate_detection_map(res_gt.final_raw_scores, gt)["pAUC_0.01"]
        print(
            f"[{idx:02d}/15] {sid:<14} ({time.perf_counter()-t0:.1f}s) | "
            f"PDBS:{m_p0:.4f}->{m_p1:.4f} (acc={res_pdbs.n_accepted}) | "
            f"GTHAD:{m_g0:.4f}->{m_g1:.4f} (acc={res_gt.n_accepted})",
            flush=True,
        )

    df = pd.DataFrame(rows)
    out_csv = out_dir / "sota_15scenes.csv"
    df.to_csv(out_csv, index=False)

    print(f"\n=== 15-SCENE SOTA BENCHMARK MACRO MEAN (total {time.perf_counter()-t_all:.1f}s) ===")
    summary = df.groupby("method", sort=False)[
        ["AUC_DF", "pAUC_0.01", "pAUC_0.05", "PD_at_1e-2", "AUPR", "AUC_F_tau", "runtime_s"]
    ].mean()
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    piv = df.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    stats = {
        "PSR_PDBSNet_vs_PDBSNet": paired_bootstrap_ci(piv["PSR-PDBSNet"], piv["PDBSNet"]),
        "PSR_GTHAD_vs_GTHAD": paired_bootstrap_ci(piv["PSR-GT-HAD"], piv["GT-HAD"]),
    }
    (out_dir / "sota_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== PAIRED STATS ===")
    for k, v in stats.items():
        print(
            f"  {k:<25}: mean={v['mean_diff']:+.4f} CI=[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] "
            f"p={v['wilcoxon_p']:.4f} W/T/L={v['wins']}/{v['ties']}/{v['losses']} worst={v['worst_drop']:+.4f}"
        )


if __name__ == "__main__":
    main()
