"""PyTorch Deep HAD Detectors (Auto-AD & RGAE) with unified PSR background trust weighting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.segmentation import slic


def set_deterministic_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_net_cube(cube: np.ndarray) -> np.ndarray:
    """Global scalar min-max scaling to [0, 1] for neural optimization (never used for CR physics)."""
    x = np.asarray(cube, dtype=np.float32)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    if xmax - xmin <= 1e-12:
        raise ValueError("Constant hyperspectral cube cannot be trained.")
    return (x - xmin) / (xmax - xmin)


class _AutoADNet(nn.Module):
    def __init__(self, in_bands: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_bands, 64, kernel_size=1)
        self.enc1 = nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1)
        self.dec1 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.dec2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.out = nn.Conv2d(64, in_bands, kernel_size=1)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.proj(x))
        h = self.act(self.enc1(h))
        h = self.act(self.enc2(h))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.act(self.dec1(h))
        h = F.interpolate(h, scale_factor=2.0, mode="bilinear", align_corners=False)
        h = self.act(self.dec2(h))
        return torch.sigmoid(self.out(h))


def fit_autoad(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    verified_bg_mask: Optional[np.ndarray] = None,
    override_internal_bg: bool = True,
    ref_recon: Optional[np.ndarray] = None,
    trust_anchor_mask: Optional[np.ndarray] = None,
    trust_reg_mu: float = 0.0,
    return_recon: bool = False,
    epochs: int = 300,
    warmup_epochs: int = 25,
    refresh_every: int = 25,
    lr: float = 1e-3,
    seed: int = 2026,
    device: str = "cuda:0",
):
    """Auto-AD-Proxy fully convolutional autoencoder with adaptive + PSR external weighting
    and optional Safe Trust-Region Background Manifold Anchor loss.

    Guaranteed equivalence: background_weight=None produces identical scores to ones.
    Final score is strictly unweighted MSE per pixel e_i = mean_b (x_i - x_hat_i)^2.
    """
    set_deterministic_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    h, w, b = cube.shape
    x_np = prepare_net_cube(cube)
    pad_h = (4 - (h % 4)) % 4
    pad_w = (4 - (w % 4)) % 4

    x_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(dev)  # (1, B, H, W)
    if pad_h > 0 or pad_w > 0:
        x_pad = F.pad(x_t, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        x_pad = x_t

    if background_weight is None:
        w_ext = torch.ones((1, h, w), dtype=torch.float32, device=dev)
    else:
        w_ext = torch.from_numpy(np.asarray(background_weight, dtype=np.float32)).unsqueeze(0).to(dev)

    vbg_t = (
        torch.from_numpy(np.asarray(verified_bg_mask, dtype=bool)).unsqueeze(0).to(dev)
        if verified_bg_mask is not None
        else None
    )

    use_tr = (
        (trust_reg_mu > 0.0)
        and (ref_recon is not None)
        and (trust_anchor_mask is not None)
        and (background_weight is not None)
        and (not np.allclose(background_weight, 1.0))
    )
    if use_tr:
        ref_t = torch.from_numpy(np.asarray(ref_recon, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(dev)
        anc_t = torch.from_numpy(np.asarray(trust_anchor_mask, dtype=np.float32)).unsqueeze(0).to(dev)
    else:
        ref_t = None
        anc_t = None

    model = _AutoADNet(b).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    a_int = torch.ones((1, h, w), dtype=torch.float32, device=dev)

    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        recon_pad = model(x_pad)
        recon = recon_pad[:, :, :h, :w]
        err = (recon - x_t).square().mean(dim=1)  # (1, H, W)

        if ep >= warmup_epochs and (ep - warmup_epochs) % refresh_every == 0:
            with torch.no_grad():
                e_det = err.detach()
                e_min = e_det.amin()
                e_max = e_det.amax()
                a_new = torch.clamp(1.0 - (e_det - e_min) / (e_max - e_min + 1e-12), 0.05, 1.0)
                if override_internal_bg and vbg_t is not None:
                    a_new = torch.where(vbg_t, torch.maximum(a_new, torch.tensor(0.80, device=dev)), a_new)
                a_int = a_new

        eff = w_ext.detach() * a_int.detach()
        loss = (eff * err).sum() / eff.sum().clamp_min(1e-12)
        if use_tr and ref_t is not None and anc_t is not None:
            tr_err = (recon - ref_t).square().mean(dim=1)
            loss = loss + float(trust_reg_mu) * (anc_t * tr_err).mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        recon = model(x_pad)[:, :, :h, :w]
        scores = (recon - x_t).square().mean(dim=1).squeeze(0).cpu().numpy().astype(np.float64)
        if return_recon:
            recon_np = recon.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            return scores, recon_np
    return scores


class _RGAENet(nn.Module):
    def __init__(self, in_bands: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.enc = nn.Linear(in_bands, hidden_dim)
        self.dec = nn.Linear(hidden_dim, in_bands)
        nn.init.xavier_uniform_(self.enc.weight)
        nn.init.zeros_(self.enc.bias)
        nn.init.xavier_uniform_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.sigmoid(self.enc(x))
        x_hat = torch.sigmoid(self.dec(z))
        return z, x_hat


def _build_superpixel_graph(x_np: np.ndarray, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build sparse superpixel Laplacian adjacency matrix A and degree D on device."""
    h, w, b = x_np.shape
    n = h * w
    x_flat = x_np.reshape(n, b)
    # PC1 via deterministic power iteration
    xc = x_flat - x_flat.mean(axis=0, keepdims=True)
    v = np.ones(b, dtype=np.float32) / math.sqrt(b)
    for _ in range(10):
        u = xc @ v
        vn = xc.T @ u
        nrm = float(np.linalg.norm(vn))
        if nrm > 1e-12:
            v = vn / nrm
    pc1 = (xc @ v).reshape(h, w)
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

    rows_l = []
    cols_l = []
    vals_l = []

    for seg_id in np.unique(labels):
        idxs = np.where(labels == seg_id)[0]
        m = idxs.size
        if m <= 1:
            continue
        # Cap ultra-large segments for fast sparse memory footprint by connecting kNN / sub-blocks
        if m > 200:
            # Connect each node to 32 random deterministic peers in same superpixel
            rng = np.random.default_rng(int(seg_id) + 17)
            for a_pos in range(m):
                peers = rng.choice(m, size=min(32, m - 1), replace=False)
                peers = peers[peers != a_pos]
                i_idx = idxs[a_pos]
                j_idxs = idxs[peers]
                d2 = np.sum((x_flat[i_idx][None, :] - x_flat[j_idxs]) ** 2, axis=1)
                h2 = float(np.median(d2[d2 > 0])) if np.any(d2 > 0) else 1.0
                w_e = np.exp(-d2 / (2.0 * h2))
                rows_l.append(np.full(j_idxs.size, i_idx, dtype=np.int64))
                cols_l.append(j_idxs.astype(np.int64))
                vals_l.append(w_e.astype(np.float32))
            continue

        pts = x_flat[idxs]  # (m, B)
        # Pairwise squared Euclidean distances
        sq = np.sum(pts * pts, axis=1, keepdims=True)
        d2_mat = np.maximum(sq + sq.T - 2.0 * (pts @ pts.T), 0.0)
        iu, ju = np.triu_indices(m, k=1)
        d2_edges = d2_mat[iu, ju]
        pos = d2_edges[d2_edges > 0]
        if pos.size > 0:
            h2 = float(np.median(pos))
            w_edges = np.exp(-d2_edges / (2.0 * h2)).astype(np.float32)
        else:
            w_edges = np.ones(d2_edges.size, dtype=np.float32)

        gi = idxs[iu].astype(np.int64)
        gj = idxs[ju].astype(np.int64)
        rows_l.extend([gi, gj])
        cols_l.extend([gj, gi])
        vals_l.extend([w_edges, w_edges])

    if not rows_l:
        idx_t = torch.zeros((2, 0), dtype=torch.long, device=dev)
        val_t = torch.zeros((0,), dtype=torch.float32, device=dev)
        adj = torch.sparse_coo_tensor(idx_t, val_t, (n, n), device=dev).coalesce()
        deg = torch.zeros(n, dtype=torch.float32, device=dev)
        return adj, deg, 1.0

    r_all = np.concatenate(rows_l)
    c_all = np.concatenate(cols_l)
    v_all = np.concatenate(vals_l)

    deg_np = np.bincount(r_all, weights=v_all, minlength=n).astype(np.float32)
    # Sum of undirected edge weights = 0.5 * sum of symmetric entries
    edge_sum = float(0.5 * np.sum(v_all))

    indices = torch.from_numpy(np.vstack([r_all, c_all])).to(dev)
    values = torch.from_numpy(v_all).to(dev)
    adj = torch.sparse_coo_tensor(indices, values, (n, n), device=dev).coalesce()
    deg = torch.from_numpy(deg_np).to(dev)
    return adj, deg, max(edge_sum, 1e-12)


def fit_rgae(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    hidden_dim: int = 64,
    graph_lambda: float = 0.01,
    epochs: int = 200,
    lr: float = 1e-3,
    seed: int = 2026,
    device: str = "cuda:1",
) -> np.ndarray:
    """RGAE-Proxy (L2,1 robust reconstruction + superpixel graph Laplacian) with PSR weighting."""
    set_deterministic_seed(seed)
    if torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        dev_str = device if int(device.split(":")[-1]) < n_gpu else "cuda:0"
        dev = torch.device(dev_str)
    else:
        dev = torch.device("cpu")

    h, w, b = cube.shape
    n = h * w
    x_np = prepare_net_cube(cube)
    adj, deg, edge_sum = _build_superpixel_graph(x_np, dev)

    x_t = torch.from_numpy(x_np.reshape(n, b)).to(dev)
    if background_weight is None:
        w_ext = torch.ones(n, dtype=torch.float32, device=dev)
    else:
        w_ext = torch.from_numpy(np.asarray(background_weight, dtype=np.float32).reshape(n)).to(dev)

    model = _RGAENet(b, hidden_dim=hidden_dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        z, x_hat = model(x_t)
        resid = torch.sqrt((x_t - x_hat).square().mean(dim=1) + 1e-12)
        loss_rec = (w_ext * resid).sum() / w_ext.sum().clamp_min(1e-12)

        az = torch.sparse.mm(adj, z)
        lz = deg.unsqueeze(1) * z - az
        # trace(Z^T L Z) = sum_{i<j} A_ij ||z_i - z_j||^2 = 0.5 * sum_{i,j} A_ij ||z_i - z_j||^2 = (Z * LZ).sum()
        graph_trace = (z * lz).sum()
        loss_graph = graph_trace / (float(hidden_dim) * edge_sum)

        loss = loss_rec + graph_lambda * loss_graph
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, x_hat = model(x_t)
        scores = torch.linalg.norm(x_t - x_hat, dim=1).reshape(h, w).cpu().numpy().astype(np.float64)
    return scores
