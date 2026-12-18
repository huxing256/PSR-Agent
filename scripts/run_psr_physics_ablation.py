"""Run Phase 3 PSR-GRX benchmark with PhysicsBackend (Decision Engine D): Mode C vs Mode B & Certified Projection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import PhysicsBackend  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.grx import fit_weighted_grx, run_irw_grx_baseline  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    scene_ids = list(manifest["scenes"].keys())

    out_dir = REPO_ROOT / "results" / "phase3_physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = PhysicsBackend()
    cfg_c = PSRConfig(w_max=1.0, enable_paired_enhancement=False)
    cfg_b = PSRConfig(w_max=1.5, enable_paired_enhancement=True)

    rows: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}

    for sid in scene_ids:
        scene = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)

        # Baselines
        grx0 = fit_weighted_grx(scene.cube, valid_mask=scene.valid_pixel_mask, rho=0.01)
        irw_st, _ = run_irw_grx_baseline(scene.cube, valid_mask=scene.valid_pixel_mask, n_iters=3, rho=0.01)
        crd0 = fit_weighted_crd(scene.cube, valid_mask=scene.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)

        # Mode C (Conservative w_max=1.0)
        t0 = time.perf_counter()
        res_c = run_psr_grx(scene, backend, cfg=cfg_c, auxiliary_crd_scores=crd0.scores)
        dt_c = time.perf_counter() - t0

        # Mode B (Paired Counterfactual Bounded Enhancement w_max=1.5)
        t0 = time.perf_counter()
        res_b = run_psr_grx(scene, backend, cfg=cfg_b, auxiliary_crd_scores=crd0.scores)
        dt_b = time.perf_counter() - t0

        m_grx = evaluate_detection_map(grx0.scores, gt)
        m_irw = evaluate_detection_map(irw_st.scores, gt, res_b.initial_candidate_mask, grx0.scores)
        m_c_raw = evaluate_detection_map(res_c.final_raw_scores, gt, res_c.initial_candidate_mask, grx0.scores)
        m_b_raw = evaluate_detection_map(res_b.final_raw_scores, gt, res_b.initial_candidate_mask, grx0.scores)
        m_b_exp = evaluate_detection_map(res_b.cert_explore.projected_scores, gt, res_b.initial_candidate_mask, grx0.scores)
        m_b_str = evaluate_detection_map(res_b.cert_strict.projected_scores, gt, res_b.initial_candidate_mask, grx0.scores)

        for name, m, dt, acc, rb, enh in [
            ("GRX", m_grx, 0.0, 0, 0, 0),
            ("IRW-GRX", m_irw, 0.0, 3, 0, 0),
            ("PSR-Phys-C-Raw", m_c_raw, dt_c, res_c.n_accepted, res_c.n_rollbacks, 0),
            ("PSR-Phys-B-Raw", m_b_raw, dt_b, res_b.n_accepted, res_b.n_rollbacks, res_b.enhanced_accepted_count),
            ("PSR-Phys-B-CertExp", m_b_exp, dt_b, res_b.n_accepted, res_b.n_rollbacks, res_b.enhanced_accepted_count),
            ("PSR-Phys-B-CertStrict", m_b_str, dt_b, res_b.n_accepted, res_b.n_rollbacks, res_b.enhanced_accepted_count),
        ]:
            rows.append(
                {
                    "scene_id": sid,
                    "method": name,
                    "runtime_s": dt,
                    "n_accepted": acc,
                    "n_rollbacks": rb,
                    "n_enhanced": enh,
                    **m,
                }
            )

        traces[sid] = {"mode_c": res_c.trace, "mode_b": res_b.trace}

        print(
            f"[{sid:<14}] "
            f"pAUC01: GRX={m_grx['pAUC_0.01']:.4f} IRW={m_irw['pAUC_0.01']:.4f} "
            f"C={m_c_raw['pAUC_0.01']:.4f} B={m_b_raw['pAUC_0.01']:.4f} "
            f"Exp={m_b_exp['pAUC_0.01']:.4f} Str={m_b_str['pAUC_0.01']:.4f} | "
            f"acc={res_b.n_accepted} enh={res_b.enhanced_accepted_count} rb={res_b.n_rollbacks}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "psr_physics_results.csv", index=False)
    (out_dir / "psr_physics_traces.json").write_text(
        json.dumps(traces, indent=2, default=str), encoding="utf-8"
    )

    cols = [
        "AUC_DF",
        "pAUC_0.01",
        "pAUC_0.05",
        "PD_at_PF_1e-2",
        "AUPR",
        "AUC_F_tau",
        "AUC_ODP",
        "R_new",
        "n_accepted",
        "n_enhanced",
    ]
    summary = df.groupby("method")[cols].mean().round(4)
    print("\n=== 15-SCENE MEAN SUMMARY (DECISION ENGINE D: PHYSICS BACKEND) ===")
    print(summary.to_string())

    # Win/Tie/Loss vs GRX on pAUC_0.01
    piv = df.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    print("\n=== WIN / TIE / LOSS vs GRX on pAUC_0.01 (tol=1e-4) ===")
    for col in ["IRW-GRX", "PSR-Phys-C-Raw", "PSR-Phys-B-Raw", "PSR-Phys-B-CertExp", "PSR-Phys-B-CertStrict"]:
        diff = piv[col] - piv["GRX"]
        w = int((diff > 1e-4).sum())
        t = int((diff.abs() <= 1e-4).sum())
        l = int((diff < -1e-4).sum())
        worst = float(diff.min())
        print(f"  {col:<22}: W={w:>2} T={t:>2} L={l:>2} | mean_delta={diff.mean():+.4f} | worst_drop={worst:+.4f}")


if __name__ == "__main__":
    main()
