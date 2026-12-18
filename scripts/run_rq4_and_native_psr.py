"""Run RQ4 Adversarial Safety Stress Test, 3D-ROC Scale Trap Control, and Native PSR-CRD across all 15 scenes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import Action, PhysicsBackend, RegionDecision  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.grx import fit_weighted_grx  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map, frozen_minmax_normalize  # noqa: E402
from src.purification.general_psr import run_psr_autoad, run_psr_crd, run_psr_rgae  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402


class CorruptedAgentBackend:
    """Wraps PhysicsBackend and injects controlled decision flips at rate p_flip (RQ4 Stress Test)."""

    def __init__(self, flip_rate: float, seed: int = 2026) -> None:
        self.base = PhysicsBackend()
        self.flip_rate = flip_rate
        self.rng = np.random.default_rng(seed)
        self.backend_id = f"corrupted-flip-{int(flip_rate*100)}pct"

    def decide_batch(
        self,
        descriptors: List[Dict[str, Any]],
        iteration: int,
        stage: str = "INITIAL",
        probe_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[RegionDecision], Dict[str, Any]]:
        decs, meta = self.base.decide_batch(descriptors, iteration, stage, probe_results)
        out: List[RegionDecision] = []
        for d in decs:
            if self.rng.random() < self.flip_rate:
                # Adversarially invert decision direction
                if d.action in (Action.TARGET, Action.POINT_TARGET):
                    flipped = Action.BACKGROUND
                elif d.action in (Action.BACKGROUND, Action.ARTIFACT, Action.ABSTAIN):
                    flipped = Action.TARGET
                else:
                    flipped = Action.TARGET
                out.append(
                    RegionDecision(
                        region_id=d.region_id,
                        action=flipped,
                        reason_codes=["CONFLICTING_EVIDENCE"],
                        evidence_refs=d.evidence_refs,
                    )
                )
            else:
                out.append(d)
        return out, meta


def run_scale_trap_experiment(manifest_path: Path, scene_ids: List[str], out_dir: Path) -> None:
    print("\n=== EXP A: 3D-ROC SCALE TRAP (S^gamma, gamma in {0.5, 1, 2, 4}) ===")
    rows = []
    for sid in scene_ids:
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)
        s0 = frozen_minmax_normalize(fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01).scores)
        for g in [0.5, 1.0, 2.0, 4.0]:
            sg = np.power(s0, g)
            m = evaluate_detection_map(sg, gt)
            rows.append({"scene_id": sid, "gamma": g, **m})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp_scale_trap.csv", index=False)
    print(
        df.groupby("gamma")[["AUC_DF", "pAUC_0.01", "AUPR", "PD_at_PF_1e-2", "AUC_D_tau", "AUC_F_tau", "AUC_SNPR"]]
        .mean()
        .round(4)
        .to_string()
    )


def run_rq4_stress_test(manifest_path: Path, scene_ids: List[str], out_dir: Path) -> None:
    print("\n=== EXP B: RQ4 ADVERSARIAL AGENT FAILURE INJECTION (10%, 20%, 40% FLIPS) ===")
    cfg = PSRConfig(w_max=1.5, enable_paired_enhancement=True)
    rows = []
    for sid in scene_ids:
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        m0 = evaluate_detection_map(grx0.scores, gt)

        for flip_rate in [0.10, 0.20, 0.40]:
            # 1. Ungated PSR under corrupted agent
            be_u = CorruptedAgentBackend(flip_rate, seed=2026 + int(flip_rate * 100))
            res_u = run_psr_grx(sc, be_u, cfg=cfg, auxiliary_crd_scores=crd0.scores, enable_validation_gate=False)
            mu = evaluate_detection_map(res_u.final_raw_scores, gt)
            rows.append({
                "scene_id": sid, "flip_rate": flip_rate, "variant": "Ungated-PSR",
                "delta_pAUC01": mu["pAUC_0.01"] - m0["pAUC_0.01"],
                "delta_AUC_DF": mu["AUC_DF"] - m0["AUC_DF"],
                "rollback_rate": res_u.n_rollbacks / max(res_u.n_accepted + res_u.n_rollbacks, 1),
                "delta_A": res_u.drift_certificate["delta_t"],
                "pAUC_0.01": mu["pAUC_0.01"],
            })

            # 2. Gated PSR (Raw / CertExp / CertStrict) under identical corrupted agent
            be_g = CorruptedAgentBackend(flip_rate, seed=2026 + int(flip_rate * 100))
            res_g = run_psr_grx(sc, be_g, cfg=cfg, auxiliary_crd_scores=crd0.scores, enable_validation_gate=True)
            for tag, sc_map in [
                ("Gated-Raw", res_g.final_raw_scores),
                ("Gated-CertExp", res_g.cert_explore.projected_scores),
                ("Gated-CertStrict", res_g.cert_strict.projected_scores),
            ]:
                mg = evaluate_detection_map(sc_map, gt)
                rows.append({
                    "scene_id": sid, "flip_rate": flip_rate, "variant": tag,
                    "delta_pAUC01": mg["pAUC_0.01"] - m0["pAUC_0.01"],
                    "delta_AUC_DF": mg["AUC_DF"] - m0["AUC_DF"],
                    "rollback_rate": res_g.n_rollbacks / max(res_g.n_accepted + res_g.n_rollbacks, 1),
                    "delta_A": res_g.drift_certificate["delta_t"],
                    "pAUC_0.01": mg["pAUC_0.01"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp_rq4_stress_test.csv", index=False)
    agg = df.groupby(["flip_rate", "variant"]).agg(
        mean_pAUC01=("pAUC_0.01", "mean"),
        mean_delta=("delta_pAUC01", "mean"),
        worst_drop=("delta_pAUC01", "min"),
        mean_delta_A=("delta_A", "mean"),
        rollback_rate=("rollback_rate", "mean"),
    ).round(4)
    print(agg.to_string())


def run_native_psr_multiparadigm(manifest_path: Path, scene_ids: List[str], out_dir: Path) -> None:
    print("\n=== EXP C: NATIVE CLOSED-LOOP PSR ON CRD, AUTO-AD, AND RGAE (15 SCENES) ===")
    backend = PhysicsBackend()
    cfg = PSRConfig(max_outer_iters=2, w_min=0.15, w_max=1.8, budget_m_minus=0.025, budget_m_plus=0.015)
    rows = []

    for sid in scene_ids:
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)

        # 1. Native PSR-CRD (GPU 0)
        res_crd = run_psr_crd(sc, backend, cfg=cfg, device="cuda:0")
        m_crd0 = evaluate_detection_map(res_crd.initial_scores, gt)
        m_crdp = evaluate_detection_map(res_crd.final_raw_scores, gt, res_crd.initial_candidate_mask, res_crd.initial_scores)
        m_crde = evaluate_detection_map(res_crd.cert_explore.projected_scores, gt, res_crd.initial_candidate_mask, res_crd.initial_scores)
        for nm, m in [("CRD-Base", m_crd0), ("CRD-PSR-Raw", m_crdp), ("CRD-PSR-CertExp", m_crde)]:
            rows.append({"scene_id": sid, "method": nm, "n_accepted": res_crd.n_accepted, **m})

        # 2. Native PSR-AutoAD (GPU 0)
        res_ae = run_psr_autoad(sc, backend, seed=2026, cfg=cfg, device="cuda:0", aux_crd_scores=res_crd.initial_scores)
        m_ae0 = evaluate_detection_map(res_ae.initial_scores, gt)
        m_aep = evaluate_detection_map(res_ae.final_raw_scores, gt, res_ae.initial_candidate_mask, res_ae.initial_scores)
        m_aee = evaluate_detection_map(res_ae.cert_explore.projected_scores, gt, res_ae.initial_candidate_mask, res_ae.initial_scores)
        for nm, m in [("AutoAD-Base", m_ae0), ("AutoAD-NativePSR-Raw", m_aep), ("AutoAD-NativePSR-CertExp", m_aee)]:
            rows.append({"scene_id": sid, "method": nm, "n_accepted": res_ae.n_accepted, **m})

        # 3. Native PSR-RGAE (GPU 1)
        res_rg = run_psr_rgae(sc, backend, seed=2026, cfg=cfg, device="cuda:1", aux_crd_scores=res_crd.initial_scores)
        m_rg0 = evaluate_detection_map(res_rg.initial_scores, gt)
        m_rgp = evaluate_detection_map(res_rg.final_raw_scores, gt, res_rg.initial_candidate_mask, res_rg.initial_scores)
        m_rge = evaluate_detection_map(res_rg.cert_explore.projected_scores, gt, res_rg.initial_candidate_mask, res_rg.initial_scores)
        for nm, m in [("RGAE-Base", m_rg0), ("RGAE-NativePSR-Raw", m_rgp), ("RGAE-NativePSR-CertExp", m_rge)]:
            rows.append({"scene_id": sid, "method": nm, "n_accepted": res_rg.n_accepted, **m})

        print(
            f"[{sid:<14}] "
            f"CRD: {m_crd0['pAUC_0.01']:.4f}->{m_crdp['pAUC_0.01']:.4f} (acc={res_crd.n_accepted}) | "
            f"AutoAD: {m_ae0['pAUC_0.01']:.4f}->{m_aep['pAUC_0.01']:.4f} (acc={res_ae.n_accepted}) | "
            f"RGAE: {m_rg0['pAUC_0.01']:.4f}->{m_rgp['pAUC_0.01']:.4f} (acc={res_rg.n_accepted})"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exp_native_multiparadigm.csv", index=False)
    print("\n=== NATIVE MULTI-PARADIGM 15-SCENE MEAN ===")
    print(
        df.groupby("method")[["AUC_DF", "pAUC_0.01", "pAUC_0.05", "PD_at_PF_1e-2", "AUPR", "AUC_F_tau", "n_accepted"]]
        .mean()
        .round(4)
        .to_string()
    )


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    scene_ids = list(manifest["scenes"].keys())
    out_dir = REPO_ROOT / "results" / "experiments_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_scale_trap_experiment(manifest_path, scene_ids, out_dir)
    run_rq4_stress_test(manifest_path, scene_ids, out_dir)
    run_native_psr_multiparadigm(manifest_path, scene_ids, out_dir)


if __name__ == "__main__":
    main()
