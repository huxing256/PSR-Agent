"""Run full 15-scene real LLM PSR-Agent (Decision Engine E via CodexCLIBackend + SHA-256 cache) with parallel workers."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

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
from src.detectors.grx import fit_weighted_grx  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402


def _process_one_scene(
    sid: str,
    scene: Any,
    gt: Any,
    grx0: Any,
    crd0_scores: Any,
    cache_dir: Path,
    model: str,
    effort: str,
    mode: str,
) -> Dict[str, Any]:
    llm_backend = CodexCLIBackend(
        cache_dir=cache_dir,
        model=model,
        reasoning_effort=effort,
        mode=mode,
    )
    phys_backend = PhysicsBackend()
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)

    t0 = time.perf_counter()
    res_d = run_psr_grx(scene, phys_backend, cfg=cfg, auxiliary_crd_scores=crd0_scores)
    dt_d = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_e = run_psr_grx(scene, llm_backend, cfg=cfg, auxiliary_crd_scores=crd0_scores)
    dt_e = time.perf_counter() - t0

    m_grx = evaluate_detection_map(grx0.scores, gt)
    m_d = evaluate_detection_map(res_d.final_raw_scores, gt, res_d.initial_candidate_mask, grx0.scores)
    m_e_raw = evaluate_detection_map(res_e.final_raw_scores, gt, res_e.initial_candidate_mask, grx0.scores)
    m_e_exp = evaluate_detection_map(res_e.cert_explore.projected_scores, gt, res_e.initial_candidate_mask, grx0.scores)
    m_e_str = evaluate_detection_map(res_e.cert_strict.projected_scores, gt, res_e.initial_candidate_mask, grx0.scores)

    scene_rows: List[Dict[str, Any]] = []
    for name, m, dt, calls, acc, enh, rb in [
        ("GRX", m_grx, 0.0, 0, 0, 0, 0),
        ("PSR-Physics-D", m_d, dt_d, 0, res_d.n_accepted, res_d.enhanced_accepted_count, res_d.n_rollbacks),
        ("PSR-Agent-E-Raw", m_e_raw, dt_e, res_e.total_api_calls, res_e.n_accepted, res_e.enhanced_accepted_count, res_e.n_rollbacks),
        ("PSR-Agent-E-CertExp", m_e_exp, dt_e, res_e.total_api_calls, res_e.n_accepted, res_e.enhanced_accepted_count, res_e.n_rollbacks),
        ("PSR-Agent-E-CertStrict", m_e_str, dt_e, res_e.total_api_calls, res_e.n_accepted, res_e.enhanced_accepted_count, res_e.n_rollbacks),
    ]:
        scene_rows.append(
            {
                "scene_id": sid,
                "method": name,
                "runtime_s": dt,
                "api_calls": calls,
                "n_accepted": acc,
                "n_enhanced": enh,
                "n_rollbacks": rb,
                **m,
            }
        )

    line = (
        f"[{sid:<14}] "
        f"pAUC01: GRX={m_grx['pAUC_0.01']:.4f} | Phys-D={m_d['pAUC_0.01']:.4f} | "
        f"Agent-E Raw={m_e_raw['pAUC_0.01']:.4f} Exp={m_e_exp['pAUC_0.01']:.4f} Str={m_e_str['pAUC_0.01']:.4f} | "
        f"calls={res_e.total_api_calls} acc={res_e.n_accepted} enh={res_e.enhanced_accepted_count} ({dt_e:.1f}s)"
    )
    print(line, flush=True)
    return {"scene_id": sid, "rows": scene_rows, "trace": {"llm_trace": res_e.trace, "phys_trace": res_d.trace}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--mode", default="record", choices=["record", "replay_strict"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out-tag", default="full15")
    args = parser.parse_args()

    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    scene_ids = args.scenes if args.scenes else list(manifest["scenes"].keys())

    out_dir = REPO_ROOT / "results" / "phase3_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / "results" / "cache"

    # Precompute GPU CRD and GRX0 sequentially so CUDA contexts don't contend across threads
    precomputed = {}
    for sid in scene_ids:
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        precomputed[sid] = (sc, gt, grx0, crd0.scores)

    all_rows: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                _process_one_scene,
                sid,
                precomputed[sid][0],
                precomputed[sid][1],
                precomputed[sid][2],
                precomputed[sid][3],
                cache_dir,
                args.model,
                args.effort,
                args.mode,
            ): sid
            for sid in scene_ids
        }
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.extend(res["rows"])
            traces[res["scene_id"]] = res["trace"]

    df = pd.DataFrame(all_rows).sort_values(["scene_id", "method"])
    df.to_csv(out_dir / f"psr_llm_{args.out_tag}.csv", index=False)
    (out_dir / f"psr_llm_{args.out_tag}_traces.json").write_text(
        json.dumps(traces, indent=2, default=str), encoding="utf-8"
    )

    cols = ["AUC_DF", "pAUC_0.01", "pAUC_0.05", "PD_at_PF_1e-2", "AUPR", "AUC_F_tau", "AUC_ODP", "R_new", "api_calls", "n_accepted", "n_enhanced"]
    print(f"\n=== FULL 15-SCENE SUMMARY ({args.out_tag}, model={args.model}) ===")
    print(df.groupby("method")[cols].mean().round(4).to_string())

    piv = df.pivot(index="scene_id", columns="method", values="pAUC_0.01")
    print("\n=== WIN / TIE / LOSS vs GRX AND vs Physics-D on pAUC_0.01 ===")
    for col in ["PSR-Physics-D", "PSR-Agent-E-Raw", "PSR-Agent-E-CertExp", "PSR-Agent-E-CertStrict"]:
        d_g = piv[col] - piv["GRX"]
        print(
            f"  {col:<22} vs GRX   : W={(d_g>1e-4).sum():>2} T={(d_g.abs()<=1e-4).sum():>2} L={(d_g<-1e-4).sum():>2} "
            f"| mean_delta={d_g.mean():+.4f} | worst={d_g.min():+.4f}"
        )
    d_ed = piv["PSR-Agent-E-Raw"] - piv["PSR-Physics-D"]
    print(
        f"  {'Agent-E vs Phys-D':<22}        : W={(d_ed>1e-4).sum():>2} T={(d_ed.abs()<=1e-4).sum():>2} L={(d_ed<-1e-4).sum():>2} "
        f"| mean_delta={d_ed.mean():+.4f}"
    )


if __name__ == "__main__":
    main()
