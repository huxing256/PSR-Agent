"""Run Auto-AD and RGAE deep baselines + PSR-purified variants in parallel on Dual GTX 1080 Ti."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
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
from src.detectors.deep_had import fit_autoad, fit_rgae  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402
from src.purification.rank_projection import certified_rank_projection  # noqa: E402


def _run_worker(detector_family: str, gpu_device: str, scene_ids: List[str], seeds: List[int]) -> List[Dict[str, Any]]:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    backend = PhysicsBackend()
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)
    rows: List[Dict[str, Any]] = []

    # 1. Mandatory equivalence check: weight=None == weight=ones
    s0 = load_scene_for_inference(scene_ids[0], manifest_path, REPO_ROOT)
    ones = np.ones(s0.cube.shape[:2], dtype=np.float64)
    if detector_family == "AutoAD":
        a_none = fit_autoad(s0.cube, background_weight=None, epochs=20, seed=2026, device=gpu_device)
        a_ones = fit_autoad(s0.cube, background_weight=ones, epochs=20, seed=2026, device=gpu_device)
    else:
        a_none = fit_rgae(s0.cube, background_weight=None, epochs=20, seed=2026, device=gpu_device)
        a_ones = fit_rgae(s0.cube, background_weight=ones, epochs=20, seed=2026, device=gpu_device)
    assert np.allclose(a_none, a_ones, rtol=1e-5, atol=1e-6), f"{detector_family} weight=None vs ones mismatch!"
    print(f"[{detector_family} @ {gpu_device}] PASS: weight=None == weight=ones equivalence check")

    for sid in scene_ids:
        scene = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)

        # Obtain PSR purified background trust weights (GT-free) using our verified PSR-GRX physics controller
        crd0 = fit_weighted_crd(scene.cube, valid_mask=scene.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2, device=gpu_device)
        psr_res = run_psr_grx(scene, backend, cfg=cfg, auxiliary_crd_scores=crd0.scores)
        w_psr = psr_res.final_weights
        verified_bg = w_psr > 1.01

        for seed in seeds:
            if detector_family == "AutoAD":
                t0 = time.perf_counter()
                s_base = fit_autoad(scene.cube, background_weight=None, epochs=300, seed=seed, device=gpu_device)
                dt_base = time.perf_counter() - t0

                t0 = time.perf_counter()
                s_psr = fit_autoad(
                    scene.cube,
                    background_weight=w_psr,
                    verified_bg_mask=verified_bg,
                    override_internal_bg=True,
                    epochs=300,
                    seed=seed,
                    device=gpu_device,
                )
                dt_psr = time.perf_counter() - t0
            else:
                t0 = time.perf_counter()
                s_base = fit_rgae(scene.cube, background_weight=None, epochs=200, seed=seed, device=gpu_device)
                dt_base = time.perf_counter() - t0

                t0 = time.perf_counter()
                s_psr = fit_rgae(scene.cube, background_weight=w_psr, epochs=200, seed=seed, device=gpu_device)
                dt_psr = time.perf_counter() - t0

            s_cert_exp = certified_rank_projection(s_base, s_psr, mode="exploration").projected_scores
            s_cert_str = certified_rank_projection(s_base, s_psr, mode="strict").projected_scores

            for suffix, sc, dt in [
                ("Base", s_base, dt_base),
                ("PSR-Raw", s_psr, dt_psr),
                ("PSR-CertExp", s_cert_exp, dt_psr),
                ("PSR-CertStrict", s_cert_str, dt_psr),
            ]:
                m = evaluate_detection_map(sc, gt)
                rows.append(
                    {
                        "scene_id": sid,
                        "method": f"{detector_family}-{suffix}",
                        "seed": seed,
                        "gpu": gpu_device,
                        "runtime_s": dt,
                        **m,
                    }
                )

        # Print per-scene mean over seeds
        sub_b = [r["pAUC_0.01"] for r in rows if r["scene_id"] == sid and r["method"] == f"{detector_family}-Base"]
        sub_p = [r["pAUC_0.01"] for r in rows if r["scene_id"] == sid and r["method"] == f"{detector_family}-PSR-Raw"]
        sub_e = [r["pAUC_0.01"] for r in rows if r["scene_id"] == sid and r["method"] == f"{detector_family}-PSR-CertExp"]
        print(
            f"[{detector_family:<6} @ {gpu_device}] {sid:<14} | "
            f"pAUC01: Base={np.mean(sub_b):.4f} -> PSR-Raw={np.mean(sub_p):.4f} | CertExp={np.mean(sub_e):.4f}"
        )

    return rows


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    scene_ids = list(manifest["scenes"].keys())
    seeds = [2026, 2027, 2028]  # 3 seeds per Codex rigorous protocol

    out_dir = REPO_ROOT / "results" / "deep_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Parallel execution across GPU 0 (Auto-AD) and GPU 1 (RGAE)
    with ProcessPoolExecutor(max_workers=2) as pool:
        f_autoad = pool.submit(_run_worker, "AutoAD", "cuda:0", scene_ids, seeds)
        f_rgae = pool.submit(_run_worker, "RGAE", "cuda:1", scene_ids, seeds)
        all_rows = f_autoad.result() + f_rgae.result()

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "deep_baselines_3seeds.csv", index=False)

    # Aggregate over seeds per scene first, then macro-mean over scenes (per Codex Section 6.5!)
    per_scene = df.groupby(["method", "scene_id"], as_index=False).mean(numeric_only=True)
    cols = ["AUC_DF", "pAUC_0.01", "pAUC_0.05", "PD_at_PF_1e-2", "AUPR", "AUC_F_tau", "AUC_ODP", "runtime_s"]
    summary = per_scene.groupby("method")[cols].mean().round(4)
    print("\n=== 15-SCENE x 3-SEED MACRO MEAN (DUAL GTX 1080 Ti) ===")
    print(summary.to_string())
    (out_dir / "deep_baselines_summary.json").write_text(
        json.dumps(summary.to_dict(orient="index"), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
