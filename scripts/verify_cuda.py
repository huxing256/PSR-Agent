"""Dual GTX 1080 Ti (Pascal sm_61) CUDA operator verification script."""

from __future__ import annotations

import torch
import torch.nn as nn


def main() -> None:
    print(f"torch={torch.__version__}, cuda={torch.version.cuda}, avail={torch.cuda.is_available()}")
    print(f"compiled_archs={torch.cuda.get_arch_list()}")
    n_gpu = torch.cuda.device_count()
    assert n_gpu >= 1, "No CUDA GPU detected!"

    for idx in range(n_gpu):
        dev = torch.device(f"cuda:{idx}")
        name = torch.cuda.get_device_name(idx)
        cap = torch.cuda.get_device_capability(idx)
        print(f"\n[GPU {idx}] {name} | capability={cap}")

        # 1. FP32 GEMM
        x = torch.randn(1024, 1024, device=dev, dtype=torch.float32)
        y = x @ x.T
        assert torch.isfinite(y).all().item(), "GEMM non-finite"

        # 2. Conv2d forward + backward + Adam step
        conv = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=1),
        ).to(dev)
        opt = torch.optim.Adam(conv.parameters(), lr=1e-3)
        inp = torch.randn(2, 16, 64, 64, device=dev)
        out = conv(inp)
        loss = torch.mean((out - inp) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss).item(), "Conv backward non-finite"

        # 3. Cholesky decomposition in FP64 on GPU
        a = torch.randn(128, 128, device=dev, dtype=torch.float64)
        spd = a @ a.T + 1e-3 * torch.eye(128, device=dev, dtype=torch.float64)
        l_mat = torch.linalg.cholesky(spd)
        assert torch.isfinite(l_mat).all().item(), "Cholesky non-finite"

        torch.cuda.synchronize(idx)
        print(f"[GPU {idx}] PASS: FP32 GEMM, Conv2d+Adam, FP64 Cholesky")


if __name__ == "__main__":
    main()
