"""Run all Route A IEEE TIP benchmark suites on dual GTX 1080 Ti GPUs:

Suite A: Online Test-Time Safe Policy Adaptation (Primal-Dual Mirror Descent) across 15 scenes
         + RQ4 10%/20%/40% decision corruption with explicit M_corr tracking (Theorem 1 Part ii).
Suite B: Deep Trust-Region Self-Refinement Objective ablation across 15 scenes
         (Baseline vs External-Weight PSR vs Trust-Region PSR on Auto-AD, PDBSNet, GT-HAD).
Suite C: Expanded 3-Platform External Cross-Sensor Generalization (frozen hyperparameters):
         AVIRIS-2 (airborne), Nuance Cri (close-range), EO-1 Hyperion (spaceborne satellite).

Outputs saved to results/routeA/.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.adaptive_policy import AdaptivePolicyConfig, run_psr_adaptive_grx  # noqa: E402
from src.agent.backends import Action, CodexCLIBackend, PhysicsBackend, RegionDecision  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    SceneData,
    SpectralMetadata,
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.deep_had import fit_autoad  # noqa: E402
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


def _make_corruptor(flip_rate: float, seed: int = 2026):
    def _corrupt(decisions: List[RegionDecision], iteration: int) -> List[RegionDecision]:
        rng = np.random.default_rng(seed + 1009 * iteration)
        out: List[RegionDecision] = []
        for d in decisions:
            if d.action in (Action.TARGET, Action.POINT_TARGET, Action.BACKGROUND) and rng.random() < flip_rate:
                flipped = Action.BACKGROUND if d.action in (Action.TARGET, Action.POINT_TARGET) else Action.TARGET
                out.append(RegionDecision(d.region_id, flipped, d.reason_codes, d.evidence_refs))
            else:
                out.append(d)
        return out
    return _corrupt


def run_suite_a(scenes: List[str], crd_cache: Dict[str, np.ndarray]) -> None:
    """Suite A: Static Engine D/E vs Adaptive Primal-Dual Policy PSR-D/E + RQ4 Corruption."""
    print("\n=== Running Suite A: Online Test-Time Safe Policy Adaptation (15 scenes) ===")
    t0 = time.time()
    cfg = PSRConfig(max_outer_iters=3, w_max=1.5, enable_paired_enhancement=True)
    pcfg = AdaptivePolicyConfig()
    phys_be = PhysicsBackend()
    llm_be = CodexCLIBackend(
        cache_dir=REPO_ROOT / "results" / "cache",
        model="gpt-6.2-sol",
        reasoning_effort="medium",
        mode="replay_strict",
    )

    class _CachedPriorBackend:
        """Uses exact SHA-256 cached Engine-E prior whenever available (100% hit at iter=0),
        falling back to deterministic PhysicsBackend on novel adaptive-trajectory packets."""
        backend_id = "codex-cached-prior-v1"

        def decide_batch(self, descriptors, iteration, stage="INITIAL", probe_results=None):
            try:
                return llm_be.decide_batch(descriptors, iteration=iteration, stage=stage, probe_results=probe_results)
            except Exception:
                return phys_be.decide_batch(descriptors, iteration=iteration, stage=stage, probe_results=probe_results)

    llm_prior_be = _CachedPriorBackend()

    rows: List[Dict[str, Any]] = []
    for sid in scenes:
        sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT)
        crd0 = crd_cache[sid]

        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        m0 = evaluate_detection_map(grx0.scores, gt)

        variants = [
            ("Static-PSR-D", lambda: run_psr_grx(sc, phys_be, cfg=cfg, auxiliary_crd_scores=crd0)),
            ("Adaptive-PSR-D", lambda: run_psr_adaptive_grx(sc, phys_be, cfg=cfg, policy_cfg=pcfg, auxiliary_crd_scores=crd0)),
            ("Static-PSR-E", lambda: run_psr_grx(sc, llm_be, cfg=cfg, auxiliary_crd_scores=crd0)),
            ("Adaptive-PSR-E", lambda: run_psr_adaptive_grx(sc, llm_prior_be, cfg=cfg, policy_cfg=pcfg, auxiliary_crd_scores=crd0)),
        ]
        for vname, fn in variants:
            res = fn()
            m_raw = evaluate_detection_map(res.final_raw_scores, gt)
            m_ce = evaluate_detection_map(res.cert_explore.projected_scores, gt)
            m_cs = evaluate_detection_map(res.cert_strict.projected_scores, gt)

            # Policy adaptation diagnostics (0 for static)
            d_th = sum(
                float(tr.get("probe_delta_theta_l1", 0.0)) + float(tr.get("shadow_delta_theta_l1", 0.0))
                for tr in res.trace
            )
            max_lam = max((float(tr.get("lam", 0.0)) for tr in res.trace), default=0.0)
            mean_kl = float(np.mean([
                float(tr.get("probe_kl_pi", 0.0)) + float(tr.get("shadow_kl_pi", 0.0))
                for tr in res.trace
            ])) if res.trace else 0.0
            final_gamma = float(res.trace[-1].get("gamma_eff", 0.5)) if res.trace else 0.5

            rows.append({
                "scene": sid,
                "variant": vname,
                "grx_pAUC01": m0["pAUC_0.01"],
                "raw_AUC_DF": m_raw["AUC_DF"],
                "raw_pAUC01": m_raw["pAUC_0.01"],
                "raw_pAUC05": m_raw["pAUC_0.05"],
                "raw_PD1e2": m_raw["PD_at_PF_1e-2"],
                "raw_AUPR": m_raw["AUPR"],
                "raw_delta_pAUC01": m_raw["pAUC_0.01"] - m0["pAUC_0.01"],
                "ce_pAUC01": m_ce["pAUC_0.01"],
                "ce_delta_pAUC01": m_ce["pAUC_0.01"] - m0["pAUC_0.01"],
                "cs_pAUC01": m_cs["pAUC_0.01"],
                "cs_delta_pAUC01": m_cs["pAUC_0.01"] - m0["pAUC_0.01"],
                "delta_A": res.drift_certificate["delta_t"],
                "h_t": res.drift_certificate["h_t"],
                "n_accepted": res.n_accepted,
                "sum_delta_theta_l1": d_th,
                "max_lambda": max_lam,
                "mean_kl_pi": mean_kl,
                "final_gamma_eff": final_gamma,
            })

    df_a = pd.DataFrame(rows)
    df_a.to_csv(OUT_DIR / "policy_adaptation_15scenes.csv", index=False)
    print(f"Suite A policy comparison finished in {time.time() - t0:.1f}s:")
    for vname, g in df_a.groupby("variant", sort=False):
        print(
            f"  {vname:16s} | Raw pAUC01={g['raw_pAUC01'].mean():.4f} (d={g['raw_delta_pAUC01'].mean():+.4f}, "
            f"worst={g['raw_delta_pAUC01'].min():+.4f}) | CS worst={g['cs_delta_pAUC01'].min():+.4f} | "
            f"dA={g['delta_A'].mean():.4f} | sum|dTheta|={g['sum_delta_theta_l1'].mean():.3f} | maxLam={g['max_lambda'].mean():.3f}"
        )

    # RQ4 Random Decision Corruption with Adaptive-PSR-D + M_corr tracking
    rq4_rows: List[Dict[str, Any]] = []
    for flip in [0.10, 0.20, 0.40]:
        for sid in scenes:
            sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
            gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT)
            grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
            m0 = evaluate_detection_map(grx0.scores, gt)
            res = run_psr_adaptive_grx(
                sc, phys_be, cfg=cfg, policy_cfg=pcfg,
                auxiliary_crd_scores=crd_cache[sid],
                decision_corruptor=_make_corruptor(flip, seed=2026),
            )
            m_raw = evaluate_detection_map(res.final_raw_scores, gt)
            m_cs = evaluate_detection_map(res.cert_strict.projected_scores, gt)
            m_l1 = float(np.mean(np.abs(res.final_weights - 1.0)))
            rq4_rows.append({
                "flip_rate": flip,
                "scene": sid,
                "raw_pAUC01": m_raw["pAUC_0.01"],
                "raw_delta": m_raw["pAUC_0.01"] - m0["pAUC_0.01"],
                "cs_pAUC01": m_cs["pAUC_0.01"],
                "cs_delta": m_cs["pAUC_0.01"] - m0["pAUC_0.01"],
                "delta_A": res.drift_certificate["delta_t"],
                "h_t": res.drift_certificate["h_t"],
                "m_l1_total": m_l1,
                "max_lambda": max((float(tr.get("lam", 0.0)) for tr in res.trace), default=0.0),
            })
    df_rq4 = pd.DataFrame(rq4_rows)
    df_rq4.to_csv(OUT_DIR / "policy_rq4_corruption.csv", index=False)
    print("Suite A RQ4 Adaptive-PSR-D corruption:")
    for flip, g in df_rq4.groupby("flip_rate"):
        print(
            f"  Flip={int(flip*100):2d}% | Raw pAUC01={g['raw_pAUC01'].mean():.4f} (worst={g['raw_delta'].min():+.4f}) | "
            f"CS pAUC01={g['cs_pAUC01'].mean():.4f} (worst={g['cs_delta'].min():+.4f}) | "
            f"mean dA={g['delta_A'].mean():.4f} | max M_L1={g['m_l1_total'].max():.4f}"
        )


def _run_deep_scene_worker(args):
    sid, crd0, dev = args
    sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
    gt = load_gt_for_evaluation(sid, MANIFEST, REPO_ROOT)
    phys_be = PhysicsBackend()
    cfg_deep = PSRConfig(max_outer_iters=2, w_min=0.15, w_max=1.8, budget_m_minus=0.025, budget_m_plus=0.015)

    out_rows: List[Dict[str, Any]] = []
    for det_name in ["AutoAD", "PDBSNet", "GT-HAD"]:
        # Baseline (exact w=None)
        if det_name == "AutoAD":
            s_base = fit_autoad(sc.cube, background_weight=None, epochs=300, seed=2026, device=dev)
            res_ext = run_psr_autoad(sc, phys_be, seed=2026, cfg=cfg_deep, device=dev, aux_crd_scores=crd0)
        elif det_name == "PDBSNet":
            s_base = fit_pdbsnet(sc.cube, background_weight=None, epochs=220, seed=2026, device=dev)
            res_ext = run_psr_generic(
                sc, "PDBSNet",
                lambda w, vbg: fit_pdbsnet(sc.cube, background_weight=w, verified_bg_mask=vbg, epochs=220, seed=2026, device=dev),
                phys_be, cfg=cfg_deep, aux_crd_scores=crd0,
            )
        else:
            s_base = fit_gthad(sc.cube, background_weight=None, epochs=180, seed=2026, device=dev)
            res_ext = run_psr_generic(
                sc, "GT-HAD",
                lambda w, vbg: fit_gthad(sc.cube, background_weight=w, verified_bg_mask=vbg, epochs=180, seed=2026, device=dev),
                phys_be, cfg=cfg_deep, aux_crd_scores=crd0,
            )

        res_tr = run_psr_trust_region_deep(
            sc, det_name, phys_be, seed=2026, cfg=cfg_deep, trust_reg_mu=0.50, device=dev, aux_crd_scores=crd0
        )

        m_b = evaluate_detection_map(s_base, gt)
        for tag, res in [("ExtWeight-PSR", res_ext), ("TrustRegion-PSR", res_tr)]:
            m_r = evaluate_detection_map(res.final_raw_scores, gt)
            m_cs = evaluate_detection_map(res.cert_strict.projected_scores, gt)
            out_rows.append({
                "scene": sid,
                "detector": det_name,
                "mode": tag,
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
    return out_rows


def run_suite_b(scenes: List[str], crd_cache: Dict[str, np.ndarray]) -> None:
    """Suite B: Deep Trust-Region Self-Refinement Ablation on dual GTX 1080 Ti GPUs."""
    print("\n=== Running Suite B: Deep Trust-Region Self-Refinement Ablation (15 scenes x 3 deep SOTA) ===")
    t0 = time.time()
    tasks = [(sid, crd_cache[sid], f"cuda:{idx % 2}") for idx, sid in enumerate(scenes)]
    all_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for res_rows in ex.map(_run_deep_scene_worker, tasks):
            all_rows.extend(res_rows)

    df_b = pd.DataFrame(all_rows)
    df_b.to_csv(OUT_DIR / "deep_trust_region_15scenes.csv", index=False)
    print(f"Suite B finished in {time.time() - t0:.1f}s:")
    for (det, mode), g in df_b.groupby(["detector", "mode"], sort=False):
        print(
            f"  {det:8s} | {mode:16s} | Base={g['base_pAUC01'].mean():.4f} -> Raw={g['raw_pAUC01'].mean():.4f} "
            f"(d={g['delta_pAUC01'].mean():+.4f}, worst={g['delta_pAUC01'].min():+.4f}) | "
            f"pAUC05={g['raw_pAUC05'].mean():.4f} | AUPR={g['raw_AUPR'].mean():.4f} | CS worst={g['cs_delta_pAUC01'].min():+.4f}"
        )


def _load_external_scene(mat_path: Path, sid: str) -> tuple[SceneData, np.ndarray]:
    d = sio.loadmat(mat_path)
    data_k = [k for k in d if not k.startswith("__") and np.asarray(d[k]).ndim == 3][0]
    gt_k = [k for k in d if not k.startswith("__") and np.asarray(d[k]).ndim == 2][0]
    cube = np.asarray(d[data_k], dtype=np.float64)
    gt = (np.asarray(d[gt_k]) > 0).astype(np.uint8)
    valid = np.all(np.isfinite(cube), axis=2)
    meta = SpectralMetadata(
        wavelength_nm_available=False,
        radiometric_calibration="unknown",
        spectral_axis="relative_band_order",
        has_negative=bool(np.min(cube[valid]) < 0.0),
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


def run_suite_c() -> None:
    """Suite C: Expanded 3-Platform External Cross-Sensor Generalization (frozen hyperparameters)."""
    print("\n=== Running Suite C: 3-Platform External Cross-Sensor Generalization ===")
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
        print(f"  Evaluating {label}: shape=({h},{w},{b}), anomalies={int(gt.sum())}")
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2, device="cuda:0").scores

        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        irw0, _ = run_irw_grx_baseline(sc.cube, valid_mask=sc.valid_pixel_mask, n_iters=3, rho=0.01)
        psr_stat = run_psr_grx(sc, phys_be, cfg=cfg_grx, auxiliary_crd_scores=crd0)
        psr_adap = run_psr_adaptive_grx(sc, phys_be, cfg=cfg_grx, policy_cfg=pcfg, auxiliary_crd_scores=crd0)

        s_pdbs = fit_pdbsnet(sc.cube, background_weight=None, epochs=220, seed=2026, device="cuda:0")
        psr_pdbs_tr = run_psr_trust_region_deep(sc, "PDBSNet", phys_be, seed=2026, cfg=cfg_deep, trust_reg_mu=0.50, device="cuda:0", aux_crd_scores=crd0)

        s_gth = fit_gthad(sc.cube, background_weight=None, epochs=180, seed=2026, device="cuda:1")
        psr_gth_tr = run_psr_trust_region_deep(sc, "GT-HAD", phys_be, seed=2026, cfg=cfg_deep, trust_reg_mu=0.50, device="cuda:1", aux_crd_scores=crd0)

        entries = [
            ("GRX", grx0.scores),
            ("IRW-GRX", irw0.scores),
            ("PSR-D (Static, Raw)", psr_stat.final_raw_scores),
            ("PSR-D (Adaptive, Raw)", psr_adap.final_raw_scores),
            ("PSR-D (Adaptive, CertStrict)", psr_adap.cert_strict.projected_scores),
            ("PDBSNet", s_pdbs),
            ("PSR-PDBSNet-TR (Raw)", psr_pdbs_tr.final_raw_scores),
            ("GT-HAD", s_gth),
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
    print(f"Suite C finished in {time.time() - t0:.1f}s:")
    print(df_c[["sensor_scene", "method", "AUC_DF", "pAUC_0.01", "pAUC_0.05", "AUPR"]].to_string(index=False))


def main() -> None:
    manifest = load_manifest(MANIFEST)
    scenes = list(manifest["scenes"].keys())
    print(f"Precomputing frozen GPU FP64 CRD auxiliary scores for {len(scenes)} primary scenes...")
    crd_cache: Dict[str, np.ndarray] = {}
    for sid in scenes:
        sc = load_scene_for_inference(sid, MANIFEST, REPO_ROOT)
        crd_cache[sid] = fit_weighted_crd(
            sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2, device="cuda:0"
        ).scores

    run_suite_a(scenes, crd_cache)
    run_suite_b(scenes, crd_cache)
    run_suite_c()
    print("\nALL Route A experiments completed cleanly!")


if __name__ == "__main__":
    main()
