"""Run Phase 2 statistical HAD baselines (GRX, IRW-GRX, CRD) across all manifest scenes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.loader import (  # noqa: E402
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.grx import fit_weighted_grx, run_irw_grx_baseline  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map  # noqa: E402


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    scene_ids = list(manifest["scenes"].keys())

    out_dir = REPO_ROOT / "results" / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for sid in scene_ids:
        scene = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)

        # 1. Standard Shrinkage GRX
        t0 = time.perf_counter()
        grx_state = fit_weighted_grx(scene.cube, valid_mask=scene.valid_pixel_mask, rho=0.01)
        dt_grx = time.perf_counter() - t0
        m_grx = evaluate_detection_map(grx_state.scores, gt)
        rows.append({"scene_id": sid, "method": "GRX", "runtime_s": dt_grx, **m_grx})

        # 2. Classical IRW-GRX (Baseline A)
        t0 = time.perf_counter()
        irw_state, _ = run_irw_grx_baseline(
            scene.cube, valid_mask=scene.valid_pixel_mask, n_iters=3, rho=0.01
        )
        dt_irw = time.perf_counter() - t0
        m_irw = evaluate_detection_map(irw_state.scores, gt)
        rows.append({"scene_id": sid, "method": "IRW-GRX", "runtime_s": dt_irw, **m_irw})

        # 3. Standard CRD (win_out=11, win_in=5, CUDA accelerated)
        t0 = time.perf_counter()
        crd_state = fit_weighted_crd(
            scene.cube,
            valid_mask=scene.valid_pixel_mask,
            win_out=11,
            win_in=5,
            reg_lambda=1e-2,
        )
        dt_crd = time.perf_counter() - t0
        m_crd = evaluate_detection_map(crd_state.scores, gt)
        rows.append({"scene_id": sid, "method": "CRD", "runtime_s": dt_crd, **m_crd})

        print(
            f"[{sid:<15}] "
            f"GRX DF={m_grx['AUC_DF']:.4f} F_tau={m_grx['AUC_F_tau']:.4f} pAUC01={m_grx['pAUC_0.01']:.4f} | "
            f"IRW DF={m_irw['AUC_DF']:.4f} F_tau={m_irw['AUC_F_tau']:.4f} pAUC01={m_irw['pAUC_0.01']:.4f} | "
            f"CRD DF={m_crd['AUC_DF']:.4f} F_tau={m_crd['AUC_F_tau']:.4f} pAUC01={m_crd['pAUC_0.01']:.4f} "
            f"({dt_grx:.2f}s/{dt_irw:.2f}s/{dt_crd:.2f}s)"
        )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "statistical_baselines.csv"
    df.to_csv(csv_path, index=False)

    summary = (
        df.groupby("method")[
            ["AUC_DF", "AUC_D_tau", "AUC_F_tau", "AUC_BS", "AUC_ODP", "pAUC_0.01", "pAUC_0.05", "AUPR", "PD_at_PF_1e-2", "runtime_s"]
        ]
        .mean()
        .round(4)
    )
    print("\n=== MEAN ACROSS ALL SCENES ===")
    print(summary.to_string())

    summary_path = out_dir / "statistical_baselines_summary.json"
    summary_path.write_text(
        json.dumps(summary.to_dict(orient="index"), indent=2), encoding="utf-8"
    )
    print(f"\nSaved to {csv_path} and {summary_path}")


if __name__ == "__main__":
    main()
