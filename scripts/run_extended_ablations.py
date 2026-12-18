"""Run extended ablations for the 12-page IEEE TGRS paper:
1. Iteration convergence T in {0, 1, 2, 3, 4}
2. Background enhancement upper-bound sensitivity w_max in {1.0, 1.25, 1.5, 2.0}
3. Evidence component ablation (w/o Material Residual, w/o Spatial/Edge, w/o CRD cross-support)
4. RGAE weight-aware dynamic graph extension A_ij^PSR = A_ij * sqrt(w_i * w_j)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from skimage.segmentation import slic

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.backends import Action, CodexCLIBackend, PhysicsBackend, RegionDecision  # noqa: E402
from src.datasets.loader import (  # noqa: E402
    load_gt_for_evaluation,
    load_manifest,
    load_scene_for_inference,
)
from src.detectors.crd import fit_weighted_crd  # noqa: E402
from src.detectors.deep_had import _RGAENet, prepare_net_cube, set_deterministic_seed  # noqa: E402
from src.detectors.grx import fit_weighted_grx  # noqa: E402
from src.metrics.evaluation import evaluate_detection_map  # noqa: E402
from src.purification.psr_loop import PSRConfig, run_psr_grx  # noqa: E402


class AblatedPhysicsBackend(PhysicsBackend):
    """PhysicsBackend with targeted evidence group ablation."""

    def __init__(self, drop_group: str) -> None:
        self.drop_group = drop_group
        self.backend_id = f"physics-ablate-{drop_group}"

    def decide_batch(
        self,
        descriptors: List[Dict[str, Any]],
        iteration: int,
        stage: str = "INITIAL",
        probe_results: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[List[RegionDecision], Dict[str, Any]]:
        mod = []
        for d in descriptors:
            dc = json.loads(json.dumps(d))
            if self.drop_group == "material":
                # Replace material decomposition with naive high values -> removes gain vs material separation
                dc["spectral"]["n_strong_material_rings"] = 3
                dc["spectral"]["n_gain_only_rings"] = 0
                dc["spectral"]["median_eta"] = 0.50
                dc["spectral"]["median_e_mat"] = dc["spectral"]["median_d_rms"]
            elif self.drop_group == "spatial_edge":
                dc["spatial"]["edge_explanation"] = 0.0
                dc["spatial"]["n_repeated_background"] = 0
                dc["spatial"]["spatial_cosine"] = 0.90
            elif self.drop_group == "crd_cross":
                dc["detector"]["q_crd0"] = None
            mod.append(dc)
        return super().decide_batch(mod, iteration, stage, probe_results)


def fit_rgae_dynamic_graph(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    weight_aware_graph: bool = True,
    hidden_dim: int = 64,
    graph_lambda: float = 0.01,
    epochs: int = 200,
    lr: float = 1e-3,
    seed: int = 2026,
    device: str = "cuda:1",
) -> np.ndarray:
    """RGAE with optional weight-aware superpixel graph A_ij^PSR = A_ij * sqrt(w_i * w_j)."""
    set_deterministic_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    h, w_dim, b = cube.shape
    n = h * w_dim
    x_np = prepare_net_cube(cube)
    x_flat = x_np.reshape(n, b)

    w_np = (
        np.ones(n, dtype=np.float32)
        if background_weight is None
        else np.asarray(background_weight, dtype=np.float32).reshape(n)
    )

    # PC1 via deterministic power iteration
    xc = x_flat - x_flat.mean(axis=0, keepdims=True)
    v = np.ones(b, dtype=np.float32) / math.sqrt(b)
    for _ in range(10):
        vn = xc.T @ (xc @ v)
        nrm = float(np.linalg.norm(vn))
        if nrm > 1e-12:
            v = vn / nrm
    pc1 = (xc @ v).reshape(h, w_dim)
    pc1 = (pc1 - pc1.min()) / max(float(pc1.max() - pc1.min()), 1e-12)

    labels = slic(
        pc1.astype(np.float64),
        n_segments=max(10, math.ceil(n / 100)),
        compactness=0.1,
        sigma=0,
        start_label=0,
        channel_axis=None,
        enforce_connectivity=True,
    ).reshape(-1)

    rows_l, cols_l, vals_l = [], [], []
    for seg_id in np.unique(labels):
        idxs = np.where(labels == seg_id)[0]
        m = idxs.size
        if m <= 1:
            continue
        if m > 200:
            rng = np.random.default_rng(int(seg_id) + 17)
            for a_pos in range(m):
                peers = rng.choice(m, size=min(32, m - 1), replace=False)
                peers = peers[peers != a_pos]
                i_idx = idxs[a_pos]
                j_idxs = idxs[peers]
                d2 = np.sum((x_flat[i_idx][None, :] - x_flat[j_idxs]) ** 2, axis=1)
                h2 = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
                w_e = np.exp(-d2 / (2.0 * h2)).astype(np.float32)
                if weight_aware_graph:
                    w_e = w_e * np.sqrt(np.clip(w_np[i_idx] * w_np[j_idxs], 1e-6, 10.0))
                rows_l.append(np.full(j_idxs.size, i_idx, dtype=np.int64))
                cols_l.append(j_idxs.astype(np.int64))
                vals_l.append(w_e)
            continue

        pts = x_flat[idxs]
        sq = np.sum(pts * pts, axis=1, keepdims=True)
        d2_mat = np.maximum(sq + sq.T - 2.0 * (pts @ pts.T), 0.0)
        iu, ju = np.triu_indices(m, k=1)
        d2_edges = d2_mat[iu, ju]
        pos = d2_edges[d2_edges > 0]
        h2 = float(np.median(pos)) if pos.size > 0 else 1.0
        w_edges = np.exp(-d2_edges / (2.0 * h2)).astype(np.float32) if pos.size > 0 else np.ones(d2_edges.size, dtype=np.float32)
        gi = idxs[iu].astype(np.int64)
        gj = idxs[ju].astype(np.int64)
        if weight_aware_graph:
            w_edges = w_edges * np.sqrt(np.clip(w_np[gi] * w_np[gj], 1e-6, 10.0))
        rows_l.extend([gi, gj])
        cols_l.extend([gj, gi])
        vals_l.extend([w_edges, w_edges])

    r_all = np.concatenate(rows_l)
    c_all = np.concatenate(cols_l)
    v_all = np.concatenate(vals_l)
    deg_np = np.bincount(r_all, weights=v_all, minlength=n).astype(np.float32)
    edge_sum = max(float(0.5 * np.sum(v_all)), 1e-12)

    adj = torch.sparse_coo_tensor(
        torch.from_numpy(np.vstack([r_all, c_all])).to(dev),
        torch.from_numpy(v_all).to(dev),
        (n, n),
        device=dev,
    ).coalesce()
    deg = torch.from_numpy(deg_np).to(dev)
    x_t = torch.from_numpy(x_flat).to(dev)
    w_ext = torch.from_numpy(w_np).to(dev)

    model = _RGAENet(b, hidden_dim=hidden_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        z, x_hat = model(x_t)
        resid = torch.sqrt((x_t - x_hat).square().mean(dim=1) + 1e-12)
        loss_rec = (w_ext * resid).sum() / w_ext.sum().clamp_min(1e-12)
        lz = deg.unsqueeze(1) * z - torch.sparse.mm(adj, z)
        loss_graph = (z * lz).sum() / (float(hidden_dim) * edge_sum)
        (loss_rec + graph_lambda * loss_graph).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, x_hat = model(x_t)
        return torch.linalg.norm(x_t - x_hat, dim=1).reshape(h, w_dim).cpu().numpy().astype(np.float64)


def main() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.yaml"
    manifest = load_manifest(manifest_path)
    scene_ids = list(manifest["scenes"].keys())
    out_dir = REPO_ROOT / "results" / "extended_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Precompute scenes & auxiliary CRD once
    pre = {}
    for sid in scene_ids:
        sc = load_scene_for_inference(sid, manifest_path, REPO_ROOT)
        gt = load_gt_for_evaluation(sid, manifest_path, REPO_ROOT)
        grx0 = fit_weighted_grx(sc.cube, valid_mask=sc.valid_pixel_mask, rho=0.01)
        crd0 = fit_weighted_crd(sc.cube, valid_mask=sc.valid_pixel_mask, win_out=11, win_in=5, reg_lambda=1e-2)
        pre[sid] = (sc, gt, grx0, crd0.scores)

    # 1. Iteration budget sensitivity T in {0, 1, 2, 3, 4} (PhysicsBackend + Cached Agent-E up to T=3)
    print("=== 1. ITERATION SENSITIVITY T in {0, 1, 2, 3, 4} ===")
    iter_rows = []
    phys = PhysicsBackend()
    for t_max in [0, 1, 2, 3, 4]:
        for sid in scene_ids:
            sc, gt, grx0, crd0 = pre[sid]
            if t_max == 0:
                m = evaluate_detection_map(grx0.scores, gt)
                iter_rows.append({"scene_id": sid, "T_max": 0, "delta_A": 0.0, "n_acc": 0, **m})
            else:
                res = run_psr_grx(sc, phys, cfg=PSRConfig(max_outer_iters=t_max, w_max=1.5), auxiliary_crd_scores=crd0)
                m = evaluate_detection_map(res.final_raw_scores, gt)
                iter_rows.append({"scene_id": sid, "T_max": t_max, "delta_A": res.drift_certificate["delta_t"], "n_acc": res.n_accepted, **m})
    df_iter = pd.DataFrame(iter_rows)
    df_iter.to_csv(out_dir / "ablation_iterations.csv", index=False)
    print(df_iter.groupby("T_max")[["AUC_DF", "pAUC_0.01", "pAUC_0.05", "AUPR", "delta_A", "n_acc"]].mean().round(4).to_string())

    # 2. w_max sensitivity {1.0, 1.25, 1.5, 2.0}
    print("\n=== 2. w_max SENSITIVITY {1.0, 1.25, 1.5, 2.0} ===")
    wmax_rows = []
    for w_max in [1.0, 1.25, 1.5, 2.0]:
        cfg = PSRConfig(max_outer_iters=3, w_max=w_max, enable_paired_enhancement=(w_max > 1.0))
        for sid in scene_ids:
            sc, gt, grx0, crd0 = pre[sid]
            res = run_psr_grx(sc, phys, cfg=cfg, auxiliary_crd_scores=crd0)
            m0 = evaluate_detection_map(grx0.scores, gt)
            m = evaluate_detection_map(res.final_raw_scores, gt)
            wmax_rows.append({
                "scene_id": sid, "w_max": w_max,
                "delta_pAUC01": m["pAUC_0.01"] - m0["pAUC_0.01"],
                "delta_A": res.drift_certificate["delta_t"],
                "n_enh": res.enhanced_accepted_count,
                **m,
            })
    df_wmax = pd.DataFrame(wmax_rows)
    df_wmax.to_csv(out_dir / "ablation_wmax.csv", index=False)
    print(df_wmax.groupby("w_max").agg(
        AUC_DF=("AUC_DF", "mean"),
        pAUC01=("pAUC_0.01", "mean"),
        AUPR=("AUPR", "mean"),
        worst_drop=("delta_pAUC01", "min"),
        delta_A=("delta_A", "mean"),
        n_enh=("n_enh", "mean"),
    ).round(4).to_string())

    # 3. Evidence Component Ablation
    print("\n=== 3. EVIDENCE COMPONENT ABLATION ===")
    comp_rows = []
    variants = [
        ("Full-Physics-D", phys, True),
        ("w/o-Material-Decomp", AblatedPhysicsBackend("material"), True),
        ("w/o-Spatial-Edge", AblatedPhysicsBackend("spatial_edge"), True),
        ("w/o-CRD-CrossSupport", AblatedPhysicsBackend("crd_cross"), True),
        ("w/o-Validation-Gate", phys, False),
    ]
    for vname, be, use_gate in variants:
        cfg = PSRConfig(max_outer_iters=3, w_max=1.5, enable_paired_enhancement=True)
        for sid in scene_ids:
            sc, gt, grx0, crd0 = pre[sid]
            res = run_psr_grx(sc, be, cfg=cfg, auxiliary_crd_scores=crd0, enable_validation_gate=use_gate)
            m0 = evaluate_detection_map(grx0.scores, gt)
            m = evaluate_detection_map(res.final_raw_scores, gt)
            comp_rows.append({
                "scene_id": sid, "variant": vname,
                "delta_pAUC01": m["pAUC_0.01"] - m0["pAUC_0.01"],
                "delta_A": res.drift_certificate["delta_t"],
                **m,
            })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "ablation_components.csv", index=False)
    print(df_comp.groupby("variant").agg(
        AUC_DF=("AUC_DF", "mean"),
        pAUC01=("pAUC_0.01", "mean"),
        AUPR=("AUPR", "mean"),
        mean_delta=("delta_pAUC01", "mean"),
        worst_drop=("delta_pAUC01", "min"),
        delta_A=("delta_A", "mean"),
    ).round(4).to_string())

    # 4. RGAE Frozen Graph vs Weight-Aware Dynamic Graph (GPU 1)
    print("\n=== 4. RGAE FROZEN GRAPH vs WEIGHT-AWARE GRAPH EXTENSION ===")
    rgae_rows = []
    for sid in scene_ids:
        sc, gt, grx0, crd0 = pre[sid]
        res_psr = run_psr_grx(sc, phys, cfg=PSRConfig(w_max=1.5), auxiliary_crd_scores=crd0)
        w_psr = res_psr.final_weights
        s_base = fit_rgae_dynamic_graph(sc.cube, background_weight=None, weight_aware_graph=False, seed=2026, device="cuda:1")
        s_froz = fit_rgae_dynamic_graph(sc.cube, background_weight=w_psr, weight_aware_graph=False, seed=2026, device="cuda:1")
        s_dyn = fit_rgae_dynamic_graph(sc.cube, background_weight=w_psr, weight_aware_graph=True, seed=2026, device="cuda:1")
        for tag, s_map in [("RGAE-Base", s_base), ("RGAE-FrozenGraph-PSR", s_froz), ("RGAE-DynamicGraph-PSR", s_dyn)]:
            m = evaluate_detection_map(s_map, gt)
            rgae_rows.append({"scene_id": sid, "method": tag, **m})
    df_rgae = pd.DataFrame(rgae_rows)
    df_rgae.to_csv(out_dir / "ablation_rgae_dynamic_graph.csv", index=False)
    print(df_rgae.groupby("method")[["AUC_DF", "pAUC_0.01", "pAUC_0.05", "PD_at_PF_1e-2", "AUPR"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
