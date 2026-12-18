"""Landmark and Recent (2022-2025) SOTA Hyperspectral Anomaly Detectors on PyTorch/CUDA:
- LSMAD   (Zhang et al., IEEE TGRS 2016): GoDec Low-Rank + Sparse Matrix Decomposition
- KIFD    (Li et al., IEEE TGRS 2020): Kernel PCA + Isolation Forest Detector
- GAED    (Xiang et al., IEEE TGRS 2022): Guided Autoencoder Detector
- LRR-Net (Li et al., IEEE TGRS 2023): Interpretable ADMM Deep Unfolding Network
- PDBSNet (Wang et al., IEEE TGRS 2023): Pixel-Shuffle Downsampling Blind-Spot Network
- GT-HAD  (Lian et al., IEEE TNNLS 2025): Gated Transformer for Hyperspectral Anomaly Detection

All deep detectors support optional PSR external background weights `background_weight`
with strict equivalence `background_weight=None == ones` and unweighted native inference scoring.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import KernelPCA, PCA
from sklearn.ensemble import IsolationForest

from src.detectors.deep_had import prepare_net_cube, set_deterministic_seed


# ---------------------------------------------------------------------------
# 1. LSMAD (Zhang et al., IEEE TGRS 2016)
# ---------------------------------------------------------------------------
def fit_lsmad(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    rank: int = 8,
    card_ratio: float = 0.05,
    max_iter: int = 15,
    rho: float = 0.01,
    seed: int = 2026,
) -> np.ndarray:
    """Low-Rank and Sparse Matrix Decomposition (GoDec) + Mahalanobis anomaly detector."""
    h, w, b = cube.shape
    n = h * w
    x = np.asarray(cube, dtype=np.float64).reshape(n, b)
    x_mean = x.mean(axis=0, keepdims=True)
    x_std = x.std(axis=0, keepdims=True) + 1e-8
    xn = (x - x_mean) / x_std

    rng = np.random.default_rng(seed)
    r = min(rank, b - 1, n - 1)
    k_sparse = max(1, int(card_ratio * n * b))

    L = xn.copy()
    S = np.zeros_like(xn)
    for _ in range(max_iter):
        # Bilateral random projection for rank-r approximation of (X - S)
        Y = xn - S
        A2 = rng.standard_normal((b, r))
        Y1 = Y @ A2
        Y2 = Y.T @ Y1
        Q, _ = np.linalg.qr(Y1, mode="reduced")
        L = Q @ (Q.T @ Y)
        # Hard threshold residual for sparse component S
        R = xn - L
        flat_abs = np.abs(R).ravel()
        if k_sparse < flat_abs.size:
            thresh = np.partition(flat_abs, flat_abs.size - k_sparse)[flat_abs.size - k_sparse]
            S = np.where(np.abs(R) >= thresh, R, 0.0)
        else:
            S = R

    # Estimate background Gaussian moments strictly from purified low-rank component L
    mu_L = L.mean(axis=0)
    dL = L - mu_L
    cov_L = (dL.T @ dL) / max(n - 1, 1)
    diag_t = np.diag(np.maximum(np.diag(cov_L), 1e-6))
    sigma_L = (1.0 - rho) * cov_L + rho * diag_t

    dx = xn - mu_L
    try:
        cho = np.linalg.cholesky(sigma_L)
        z = np.linalg.solve(cho, dx.T)
        scores = np.sum(z * z, axis=0)
    except np.linalg.LinAlgError:
        inv_s = np.linalg.pinv(sigma_L)
        scores = np.einsum("ni,ij,nj->n", dx, inv_s, dx)

    scores = np.maximum(scores, 0.0).reshape(h, w)
    if valid_mask is not None:
        scores = np.where(valid_mask, scores, 0.0)
    return scores.astype(np.float64)


# ---------------------------------------------------------------------------
# 2. KIFD (Li et al., IEEE TGRS 2020)
# ---------------------------------------------------------------------------
def fit_kifd(
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    n_components: int = 16,
    n_estimators: int = 100,
    seed: int = 2026,
) -> np.ndarray:
    """Kernel PCA + Isolation Forest Detector (KIFD)."""
    h, w, b = cube.shape
    n = h * w
    x = np.asarray(cube, dtype=np.float64).reshape(n, b)
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)

    # Fit KernelPCA on a deterministic subsample for scalable O(N) Nystrom transform
    rng = np.random.default_rng(seed)
    n_sub = min(n, 600)
    sub_idx = rng.choice(n, size=n_sub, replace=False)
    n_comp = min(n_components, b, n_sub - 1)
    kpca = KernelPCA(n_components=n_comp, kernel="rbf", random_state=seed)
    kpca.fit(x[sub_idx])
    feat_k = kpca.transform(x)

    # Global Isolation Forest in kernel feature space + spectral PCA space
    pca = PCA(n_components=min(8, b), random_state=seed)
    feat_p = pca.fit_transform(x)
    feats = np.concatenate([feat_k, feat_p], axis=1)

    iforest = IsolationForest(
        n_estimators=n_estimators,
        max_samples=min(256, n),
        contamination="auto",
        random_state=seed,
        n_jobs=4,
    )
    iforest.fit(feats)
    # Negate decision_function so higher = more anomalous
    scores = (-iforest.score_samples(feats)).reshape(h, w)
    if valid_mask is not None:
        scores = np.where(valid_mask, scores, 0.0)
    return scores.astype(np.float64)


# ---------------------------------------------------------------------------
# 3. GAED (Xiang et al., IEEE TGRS 2022)
# ---------------------------------------------------------------------------
class _GAEDNet(nn.Module):
    def __init__(self, in_bands: int, h1: int = 64, h2: int = 24) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_bands, h1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(h1, h2),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.dec = nn.Sequential(
            nn.Linear(h2, h1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(h1, in_bands),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


def _compute_guided_map(x_np: np.ndarray) -> np.ndarray:
    """Curvature/residual guided map suppressing candidate anomalies during GAED training."""
    h, w, b = x_np.shape
    # Local 5x5 smooth reference minus pixel -> high residual = lower guidance weight
    smooth = np.empty_like(x_np)
    for c in range(b):
        smooth[:, :, c] = uniform_filter(x_np[:, :, c], size=5, mode="reflect")
    resid = np.mean((x_np - smooth) ** 2, axis=2)
    r_min, r_max = float(resid.min()), float(resid.max())
    r_norm = (resid - r_min) / (r_max - r_min + 1e-12)
    # Guided suppression map g_i in [0.05, 1.0]
    return np.clip(np.exp(-4.0 * r_norm), 0.05, 1.0).astype(np.float32)


def fit_gaed(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    epochs: int = 220,
    lr: float = 2e-3,
    seed: int = 2026,
    device: str = "cuda:0",
) -> np.ndarray:
    """Guided Autoencoder Detector (GAED, IEEE TGRS 2022) with optional PSR weighting."""
    set_deterministic_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    h, w, b = cube.shape
    n = h * w
    x_np = prepare_net_cube(cube)
    g_map = _compute_guided_map(x_np).reshape(n)

    x_t = torch.from_numpy(x_np.reshape(n, b)).to(dev)
    g_t = torch.from_numpy(g_map).to(dev)
    if background_weight is None:
        w_ext = torch.ones(n, dtype=torch.float32, device=dev)
    else:
        w_ext = torch.from_numpy(np.asarray(background_weight, dtype=np.float32).reshape(n)).to(dev)

    eff = (g_t * w_ext).detach()
    eff_sum = eff.sum().clamp_min(1e-12)

    model = _GAEDNet(b).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        x_hat = model(x_t)
        err = (x_hat - x_t).square().mean(dim=1)
        loss = (eff * err).sum() / eff_sum
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        x_hat = model(x_t)
        scores = (x_hat - x_t).square().mean(dim=1).cpu().numpy().reshape(h, w)
    return scores.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. LRR-Net (Li et al., IEEE TGRS 2023)
# ---------------------------------------------------------------------------
class _LRRUnfoldNet(nn.Module):
    """Interpretable ADMM-unrolled Low-Rank Representation Network (LRR-Net)."""

    def __init__(self, in_bands: int, dict_atoms: torch.Tensor, n_stages: int = 3) -> None:
        super().__init__()
        # dict_atoms: (B, P)
        self.register_buffer("D", dict_atoms)
        p = dict_atoms.shape[1]
        self.n_stages = n_stages
        # Learnable ADMM step sizes, shrinkage thresholds, and refinement projections
        self.log_mu = nn.ParameterList([nn.Parameter(torch.tensor(0.0)) for _ in range(n_stages)])
        self.log_lam = nn.ParameterList([nn.Parameter(torch.tensor(-2.2)) for _ in range(n_stages)])
        self.z_proj = nn.ModuleList([nn.Linear(p, p, bias=False) for _ in range(n_stages)])
        for m in self.z_proj:
            nn.init.eye_(m.weight)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N, B)
        D = self.D  # (B, P)
        p = D.shape[1]
        eye_p = torch.eye(p, device=x.device, dtype=x.dtype)
        DtD = D.T @ D  # (P, P)
        S = torch.zeros_like(x)
        Y = torch.zeros_like(x)
        Z = torch.zeros((x.shape[0], p), device=x.device, dtype=x.dtype)

        for k in range(self.n_stages):
            mu = F.softplus(self.log_mu[k]) + 0.2
            lam = F.softplus(self.log_lam[k]) + 1e-3
            # Closed-form Z update: (D^T D + I) Z^T = D^T (X - S + Y/mu)^T
            rhs = (x - S + Y / mu) @ D  # (N, P)
            Z = torch.linalg.solve(DtD + eye_p, rhs.T).T
            Z = self.z_proj[k](Z)
            # Row-wise l_{2,1} proximal shrinkage for sparse anomaly S
            V = x - Z @ D.T + Y / mu  # (N, B)
            v_norm = torch.linalg.norm(V, dim=1, keepdim=True).clamp_min(1e-8)
            shrink = torch.clamp(1.0 - (lam / mu) / v_norm, min=0.0)
            S = shrink * V
            # Dual variable update
            Y = Y + mu * (x - Z @ D.T - S)

        bg_recon = Z @ D.T
        return bg_recon, S


def fit_lrrnet(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    n_atoms: int = 32,
    epochs: int = 160,
    lr: float = 5e-3,
    seed: int = 2026,
    device: str = "cuda:0",
) -> np.ndarray:
    """LRR-Net (Li et al., IEEE TGRS 2023): ADMM Deep Unfolding Network for HAD."""
    set_deterministic_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    h, w, b = cube.shape
    n = h * w
    x_np = prepare_net_cube(cube).reshape(n, b)

    # Build background dictionary via deterministic MiniBatchKMeans centroids (weighted if PSR)
    k_cl = min(n_atoms, max(8, n // 200))
    km = MiniBatchKMeans(n_clusters=k_cl, random_state=seed, n_init=3, batch_size=min(1024, n))
    if background_weight is None:
        sample_w = None
        w_ext = torch.ones(n, dtype=torch.float32, device=dev)
    else:
        sample_w = np.asarray(background_weight, dtype=np.float64).reshape(n)
        w_ext = torch.from_numpy(sample_w.astype(np.float32)).to(dev)
    km.fit(x_np, sample_weight=sample_w)
    D_np = km.cluster_centers_.T.astype(np.float32)  # (B, P)
    # Normalize dictionary atoms
    D_np = D_np / (np.linalg.norm(D_np, axis=0, keepdims=True) + 1e-8)

    x_t = torch.from_numpy(x_np.astype(np.float32)).to(dev)
    D_t = torch.from_numpy(D_np).to(dev)

    model = _LRRUnfoldNet(b, D_t, n_stages=3).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w_sum = w_ext.sum().clamp_min(1e-12)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        bg_recon, S = model(x_t)
        rec_err = (x_t - bg_recon - S).square().mean(dim=1)
        s_l2 = torch.sqrt(S.square().mean(dim=1) + 1e-8)
        bg_err = (x_t - bg_recon).square().mean(dim=1)
        # Background-weighted LRR-Net objective
        loss = (w_ext * (rec_err + 0.35 * bg_err)).sum() / w_sum + 0.08 * s_l2.mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        bg_recon, S = model(x_t)
        # Native LRR-Net anomaly score: l2 norm of sparse anomaly + residual
        scores = torch.linalg.norm(x_t - bg_recon, dim=1).cpu().numpy().reshape(h, w)
    return scores.astype(np.float64)


# ---------------------------------------------------------------------------
# 5. PDBSNet (Wang et al., IEEE TGRS 2023)
# ---------------------------------------------------------------------------
class _MaskedCenterConv2d(nn.Conv2d):
    """3x3 convolution whose center weight (1, 1) is strictly zeroed (blind-spot)."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation)
        mask = torch.ones_like(self.weight)
        mask[:, :, 1, 1] = 0.0
        self.register_buffer("center_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight * self.center_mask, self.bias, self.stride, self.padding, self.dilation)


class _PDBSNetModel(nn.Module):
    """Pixel-Shuffle Downsampling Blind-Spot Network (PDBSNet, IEEE TGRS 2023)."""

    def __init__(self, in_bands: int, hidden: int = 64) -> None:
        super().__init__()
        self.bs1 = _MaskedCenterConv2d(in_bands, hidden, dilation=1)
        self.bs2 = _MaskedCenterConv2d(in_bands, hidden, dilation=2)
        self.head = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(hidden, in_bands, kernel_size=1),
            nn.Sigmoid(),
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Strict blind-spot: only masked center-zero convs followed by 1x1 spectral MLP
        h1 = self.act(self.bs1(x))
        h2 = self.act(self.bs2(x))
        return self.head(torch.cat([h1, h2], dim=1))


def fit_pdbsnet(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    verified_bg_mask: Optional[np.ndarray] = None,
    ref_recon: Optional[np.ndarray] = None,
    trust_anchor_mask: Optional[np.ndarray] = None,
    trust_reg_mu: float = 0.0,
    return_recon: bool = False,
    pd_stride: int = 2,
    epochs: int = 220,
    lr: float = 2e-3,
    seed: int = 2026,
    device: str = "cuda:0",
):
    """PDBSNet (Wang et al., IEEE TGRS 2023): Pixel-Shuffle Downsampling Blind-Spot Network.

    Guaranteed equivalence: background_weight=None == ones.
    Final score is strictly unweighted per-pixel blind-spot reconstruction error.
    """
    set_deterministic_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    h, w, b = cube.shape
    x_np = prepare_net_cube(cube)
    pad_h = (pd_stride - (h % pd_stride)) % pd_stride
    pad_w = (pd_stride - (w % pd_stride)) % pd_stride

    x_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(dev)  # (1, B, H, W)
    if pad_h > 0 or pad_w > 0:
        x_pad = F.pad(x_t, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        x_pad = x_t

    # Pixel-shuffle downsampling: split (1, B, H', W') into (pd^2, B, H'/pd, W'/pd)
    def pd_down(t: torch.Tensor) -> torch.Tensor:
        subs = []
        for dy in range(pd_stride):
            for dx in range(pd_stride):
                subs.append(t[:, :, dy::pd_stride, dx::pd_stride])
        return torch.cat(subs, dim=0)

    def pd_up(t: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        out = torch.zeros((1, t.shape[1], hp, wp), dtype=t.dtype, device=t.device)
        idx = 0
        for dy in range(pd_stride):
            for dx in range(pd_stride):
                out[:, :, dy::pd_stride, dx::pd_stride] = t[idx : idx + 1]
                idx += 1
        return out

    hp, wp = x_pad.shape[2], x_pad.shape[3]
    x_pd = pd_down(x_pad)

    if background_weight is None:
        w_ext = torch.ones((1, 1, h, w), dtype=torch.float32, device=dev)
    else:
        w_ext = torch.from_numpy(np.asarray(background_weight, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
    if pad_h > 0 or pad_w > 0:
        w_pad = F.pad(w_ext, (0, pad_w, 0, pad_h), mode="reflect")
    else:
        w_pad = w_ext
    w_pd = pd_down(w_pad).squeeze(1).detach()  # (pd^2, H'/pd, W'/pd)
    w_sum = w_pd.sum().clamp_min(1e-12)

    use_tr = (
        (trust_reg_mu > 0.0)
        and (ref_recon is not None)
        and (trust_anchor_mask is not None)
        and (background_weight is not None)
        and (not np.allclose(background_weight, 1.0))
    )
    if use_tr:
        ref_t = torch.from_numpy(np.asarray(ref_recon, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0).to(dev)
        anc_t = torch.from_numpy(np.asarray(trust_anchor_mask, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(dev)
        if pad_h > 0 or pad_w > 0:
            ref_pad = F.pad(ref_t, (0, pad_w, 0, pad_h), mode="reflect")
            anc_pad = F.pad(anc_t, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            ref_pad, anc_pad = ref_t, anc_t
        ref_pd = pd_down(ref_pad).detach()
        anc_pd = pd_down(anc_pad).squeeze(1).detach()
    else:
        ref_pd = None
        anc_pd = None

    model = _PDBSNetModel(b, hidden=64).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        recon_pd = model(x_pd)
        err = (recon_pd - x_pd).abs().mean(dim=1) + 0.5 * (recon_pd - x_pd).square().mean(dim=1)
        loss = (w_pd * err).sum() / w_sum
        if use_tr and ref_pd is not None and anc_pd is not None:
            tr_err = (recon_pd - ref_pd).square().mean(dim=1)
            loss = loss + float(trust_reg_mu) * (anc_pd * tr_err).mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        recon_pd = model(x_pd)
        recon_full = pd_up(recon_pd, hp, wp)[:, :, :h, :w]
        scores = (recon_full - x_t).square().mean(dim=1).squeeze(0).cpu().numpy().astype(np.float64)
        if return_recon:
            recon_np = recon_full.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            return scores, recon_np
    return scores


# ---------------------------------------------------------------------------
# 6. GT-HAD (Lian et al., IEEE TNNLS 2025)
# ---------------------------------------------------------------------------
class _GTHADNet(nn.Module):
    """Gated Transformer for Hyperspectral Anomaly Detection (GT-HAD, IEEE TNNLS 2025).

    Uses a Content Similarity Gate (CSG) comparing each pixel embedding against its
    local background neighborhood token, combined with multi-head spectral-spatial
    self-attention across non-overlapping spatial windows.
    """

    def __init__(self, in_bands: int, d_model: int = 48, n_heads: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_bands, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        # Learnable gate projection for Content Similarity Gate (CSG)
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, in_bands),
            nn.Sigmoid(),
        )

    def forward(self, x_win: torch.Tensor, bg_tok: torch.Tensor) -> torch.Tensor:
        # x_win: (N_win, W_tok, B), bg_tok: (N_win, W_tok, B) surrounding mean spectrum
        z = self.in_proj(x_win)
        zb = self.in_proj(bg_tok)
        # Content Similarity Gate: down-gates anomalous self-features, passes background context
        cos_sim = F.cosine_similarity(z, zb, dim=-1).unsqueeze(-1).clamp(0.0, 1.0)
        g = self.gate_mlp(torch.cat([z * cos_sim, zb], dim=-1))
        z_gated = g * z + (1.0 - g) * zb

        zn = self.norm1(z_gated)
        attn_out, _ = self.attn(zn, zn, zn, need_weights=False)
        h = z_gated + attn_out
        h = h + self.ffn(self.norm2(h))
        return self.out_proj(h)


def fit_gthad(
    cube: np.ndarray,
    background_weight: Optional[np.ndarray] = None,
    verified_bg_mask: Optional[np.ndarray] = None,
    ref_recon: Optional[np.ndarray] = None,
    trust_anchor_mask: Optional[np.ndarray] = None,
    trust_reg_mu: float = 0.0,
    return_recon: bool = False,
    win_size: int = 10,
    epochs: int = 180,
    lr: float = 2e-3,
    seed: int = 2026,
    device: str = "cuda:0",
):
    """GT-HAD (Lian et al., IEEE TNNLS 2025): Gated Transformer for HAD.

    Guaranteed equivalence: background_weight=None == ones.
    Final score is strictly unweighted per-pixel reconstruction error.
    """
    set_deterministic_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    h, w, b = cube.shape
    x_np = prepare_net_cube(cube)

    # Compute local background context (excluding center via 5x5 ring average)
    k5 = np.empty_like(x_np)
    for c in range(b):
        k5[:, :, c] = (25.0 * uniform_filter(x_np[:, :, c], size=5, mode="reflect") - x_np[:, :, c]) / 24.0

    pad_h = (win_size - (h % win_size)) % win_size
    pad_w = (win_size - (w % win_size)) % win_size

    def to_windows(arr: np.ndarray) -> tuple[torch.Tensor, int, int]:
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)
        if pad_h > 0 or pad_w > 0:
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
        _, ch, hp, wp = t.shape
        nh, nw = hp // win_size, wp // win_size
        # (1, C, nh, ws, nw, ws) -> (nh*nw, ws*ws, C)
        t_w = t.view(1, ch, nh, win_size, nw, win_size).permute(0, 2, 4, 3, 5, 1).reshape(nh * nw, win_size * win_size, ch)
        return t_w, hp, wp

    def from_windows(t_w: torch.Tensor, hp: int, wp: int, ch: int) -> torch.Tensor:
        nh, nw = hp // win_size, wp // win_size
        t = t_w.view(1, nh, nw, win_size, win_size, ch).permute(0, 5, 1, 3, 2, 4).reshape(1, ch, hp, wp)
        return t

    x_win, hp, wp = to_windows(x_np)
    bg_win, _, _ = to_windows(k5)

    if background_weight is None:
        w_np = np.ones((h, w, 1), dtype=np.float32)
    else:
        w_np = np.asarray(background_weight, dtype=np.float32)[:, :, None]
    w_win, _, _ = to_windows(w_np)
    w_win = w_win.squeeze(-1).detach()  # (N_win, W_tok)
    w_sum = w_win.sum().clamp_min(1e-12)

    use_tr = (
        (trust_reg_mu > 0.0)
        and (ref_recon is not None)
        and (trust_anchor_mask is not None)
        and (background_weight is not None)
        and (not np.allclose(background_weight, 1.0))
    )
    if use_tr:
        ref_win, _, _ = to_windows(np.asarray(ref_recon, dtype=np.float32))
        anc_win, _, _ = to_windows(np.asarray(trust_anchor_mask, dtype=np.float32)[:, :, None])
        ref_win = ref_win.detach()
        anc_win = anc_win.squeeze(-1).detach()
    else:
        ref_win = None
        anc_win = None

    model = _GTHADNet(b, d_model=48, n_heads=4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        recon_win = model(x_win, bg_win)
        err = (recon_win - x_win).square().mean(dim=-1)
        loss = (w_win * err).sum() / w_sum
        if use_tr and ref_win is not None and anc_win is not None:
            tr_err = (recon_win - ref_win).square().mean(dim=-1)
            loss = loss + float(trust_reg_mu) * (anc_win * tr_err).mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        recon_win = model(x_win, bg_win)
        recon_full = from_windows(recon_win, hp, wp, b)[:, :, :h, :w]
        x_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(dev)
        scores = (recon_full - x_t).square().mean(dim=1).squeeze(0).cpu().numpy().astype(np.float64)
        if return_recon:
            recon_np = recon_full.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
            return scores, recon_np
    return scores
