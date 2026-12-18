# PSR-Agent: Safeguarded Iterative Background Purification With Certified Rank Retention for High-Dimensional Hyperspectral Anomaly Detection

**Authors:** Xing Hu†, Qianqian Duan†, Huiliang Shang\*, and Dawei Zhang\*  
(*†Xing Hu and Qianqian Duan contributed equally to this work. \*Corresponding authors: Huiliang Shang and Dawei Zhang.*)
- **Xing Hu, Dawei Zhang:** School of Optical-Electrical and Computer Engineering, University of Shanghai for Science and Technology, Shanghai 200093, China.
- **Qianqian Duan:** School of Electronic and Electrical Engineering, Shanghai University of Engineering Science, Shanghai 201620, China.
- **Huiliang Shang:** College of Future Information Technology, Fudan University, Shanghai 200433, China.

Official reproducible codebase, evaluation suite, frozen SHA-256 offline replay caches, and manuscript source for **PSR-Agent** (submitted to *IEEE Transactions on Image Processing*).

---

## Highlights

- **Theoretical Diagnosis (Proposition 1 & 3D-ROC Scale Sensitivity):** Proves that reducing a pixel's background weight in weighted shrinkage RX detection cannot decrease its own anomaly score (strictly increasing it whenever $x_i \neq \mu$), explaining self-feedback false-alarm collapse, and quantifies how ranking-preserving score transforms ($S \mapsto S^\gamma$) distort threshold-integrated 3D-ROC areas.
- **Online Test-Time Policy Adaptation & Deep Trust-Region Self-Refinement:** Pairs metadata-aware spectral–spatial evidence with a label-free online policy $\pi_{\theta_t,\lambda_t}$ (updated via projected mirror descent with GKL bisection and drift-driven feedback control from counterfactual and shadow evaluations), alongside a differentiable soft trust-region background-manifold objective ($\mathcal{L}_{\mathrm{TR}}$) for deep reconstruction detectors (`Auto-AD`, `PDBSNet`, `GT-HAD`) preserving exact uniform-weight objective equivalence.
- **Unified Safety Theory (Theorem 1 & Proposition 2):** Establishes a uniform multi-step whitened score envelope, isolated corrupted-mass error propagation bounds accounting for unequal region sizes, conditional finite-step monotone surrogate termination under a frozen review partition, and a detector-independent $O(K\log K)$ **Certified Rank Projection** guaranteeing $\ge 90\%$ retention of baseline normalized $\mathrm{pAUC}_{0.01}$ under $M \ge 0.9N$.
- **Zero-API Offline Replay & Cross-Platform Validation:** Every LLM decision packet is SHA-256 content-addressed so all GRX agent metrics reproduce identically offline with **0 API calls**, validated across 15 primary scenes and three external platforms: airborne (`AVIRIS-2`), close-range (`Nuance Cri`), and spaceborne satellite (`EO-1 Hyperion`).

---

## Repository Structure

```text
psr-had-agent/
├── data/
│   └── manifest.yaml                 # SHA-256 dataset manifest & metadata audit (15 scenes)
├── src/
│   ├── datasets/loader.py            # Strict GT-isolated dataset loader
│   ├── detectors/
│   │   ├── grx.py                    # FP64 Cholesky shrinkage GRX, IRW-GRX, Prop. 1 & 2
│   │   ├── crd.py                    # CUDA FP64 dictionary-weighted CRD
│   │   ├── deep_had.py               # PyTorch Auto-AD & RGAE (w=None == w=1 parity)
│   │   └── sota_had.py               # Unified PyTorch/NumPy LSMAD, KIFD, GAED, LRR-Net, PDBSNet, GT-HAD
│   ├── physics/
│   │   ├── proposal.py               # 4-scale rank-tail proposer + secondary channel
│   │   └── descriptors.py            # Material-vs-gain, 8-sector edge, 2D FFT, CRD evidence
│   ├── agent/
│   │   ├── backends.py               # Deterministic Engine D + Isolated LLM Engine E + SHA-256 cache
│   │   └── adaptive_policy.py        # Online test-time mirror-descent policy & drift-driven control
│   ├── purification/
│   │   ├── rank_projection.py        # Proposition 2 O(K log K) certified rank projection
│   │   ├── psr_loop.py               # 4-layer validation gate, paired shadow refit, rollback
│   │   └── general_psr.py            # Detector-agnostic closed-loop PSR + Deep Trust-Region L_TR
│   └── metrics/evaluation.py         # Exact step-integral 3D-ROC, pAUC_0.01, PD@PF, AUPR, R_new
├── scripts/
│   ├── run_sota_benchmarks.py        # 15-scene benchmark across classical & 2022–2025 SOTA
│   ├── run_tip_synthetic_study.py    # 5-seed controlled synthetic confounder & SNR study
│   ├── run_tip_multiseed_and_ablation.py  # Engine-E no-probe ablation, 3-seed deep std
│   ├── run_routeA_experiments.py     # Online policy adaptation + RQ4 corruption sweep
│   ├── run_routeA_suites_bc.py       # Deep trust-region ablation + 3-platform external sensors
│   ├── generate_ieee_schematics.py   # 3D isometric Times New Roman schematics with real HSI thumbnails
│   ├── generate_paper_figures_and_stats.py
│   └── generate_intermediate_and_results.py
├── results/                          # Frozen CSVs, statistical JSONs, and SHA-256 offline replay cache
├── tests/                            # Automated theorem & parity verification unit tests
└── paper/                            # LaTeX source (main.tex, references.bib, vector figures)
```

---

## Quick Start & Reproducibility

### 1. Environment Setup (Python 3.11 + PyTorch CUDA)
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows: .venv\Scripts\activate
pip install torch numpy scipy scikit-learn scikit-image h5py matplotlib pandas pyyaml pytest
```

### 2. Run Theorem & Parity Unit Tests
```bash
python -m pytest tests/ -q
```
Verifies Proposition 1 finite-difference accuracy ($<10^{-6}$), Theorem 1 multi-step whitened drift & corrupted-mass bounds, online policy GKL projection & dual risk monotonicity, Proposition 2 rank retention over all 254 nondegenerate binary labelings at $N=8$, and deep trust-region $w=\text{None} \equiv w=\mathbf{1}$ parity (13/13 unit tests).

### 3. Datasets
Download the publicly available **ABU (Airport–Beach–Urban)**, **HYDICE Urban**, **San Diego**, and external **AVIRIS-2 / Nuance Cri / EO-1 Hyperion** benchmarks into `data/raw/` and `data/external/` following the SHA-256 checksums in `data/manifest.yaml`.

### 4. Reproduce Key Experiments (0 API Calls via Cached Replay)
```bash
# Controlled synthetic study (5 seeds x confounder ratio & SNR)
python scripts/run_tip_synthetic_study.py

# 15-scene SOTA comparison (LSMAD, KIFD, GAED, LRR-Net, PDBSNet, GT-HAD + PSR)
python scripts/run_sota_benchmarks.py

# Online policy adaptation (15 scenes + RQ4 corruption sweep, 0 API calls)
python scripts/run_routeA_experiments.py

# Deep trust-region ablation (process-isolated dual-GPU) & 3-platform external generalization
python scripts/run_routeA_suites_bc.py
```

---

## Citation

If you find this code or paper useful, please cite:
```bibtex
@article{hu2026psragent,
  author  = {Hu, Xing and Duan, Qianqian and Shang, Huiliang and Zhang, Dawei},
  title   = {{PSR-Agent}: Safeguarded Iterative Background Purification With Certified Rank Retention for High-Dimensional Hyperspectral Anomaly Detection},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  note    = {Submitted}
}
```

## License
This repository is released under the [MIT License](LICENSE). Third-party hyperspectral datasets retain their respective original licenses.
