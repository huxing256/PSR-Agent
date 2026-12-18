# PSR-Agent: Physics-Guided Agentic Reasoning for Safeguarded Iterative Background Purification in Hyperspectral Anomaly Detection

**Authors:** Xing Hu\*, Qianqian Duan\*, Huiliang Shang, and Dawei Zhang  
(*\*Xing Hu and Qianqian Duan contributed equally to this work.*)

Official reproducible codebase, evaluation suite, frozen SHA-256 offline replay caches, and manuscript source for **PSR-Agent** (submitted to *IEEE Transactions on Image Processing*).

---

## Highlights

- **Theoretical Diagnosis (Proposition 1 & 3D-ROC Scale Sensitivity):** Proves that reducing a pixel's background weight in weighted shrinkage RX detection cannot decrease its own anomaly score (strictly increasing it whenever $x_i \neq \mu$), explaining self-feedback false-alarm collapse, and quantifies how ranking-preserving score transforms ($S \mapsto S^\gamma$) distort threshold-integrated 3D-ROC areas.
- **Metadata-Aware Evidence & Active Counterfactual Probing:** Decouples uncalibrated hyperspectral cubes into signed native, robust, and neural views; separates broadband spectral material differences from gain-only illumination shifts and 2D FFT striping; and invokes a deterministic local `PROBE_BACKGROUND` tool under strict anti-hallucination validation.
- **Label-Free Safeguards (Propositions 2 & 3):** Combines a four-layer validation gate with automatic rollback, a whitened covariance drift bound for GRX ($\delta_A \le 0.25$), and a detector-independent $O(K\log K)$ **Certified Rank Projection** guaranteeing $\ge 90\%$ retention of baseline normalized $\mathrm{pAUC}_{0.01}$ under $M \ge 0.9N$.
- **Zero-API Offline Replay:** Every LLM decision packet is SHA-256 content-addressed so all GRX agent metrics reproduce identically offline with **0 API calls**.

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
│   ├── agent/backends.py             # Deterministic Engine D + Isolated LLM Engine E + SHA-256 cache
│   ├── purification/
│   │   ├── rank_projection.py        # Proposition 3 O(K log K) certified rank projection
│   │   ├── psr_loop.py               # 4-layer validation gate, paired shadow refit, rollback
│   │   └── general_psr.py            # Detector-agnostic native closed-loop PSR wrapper
│   └── metrics/evaluation.py         # Exact step-integral 3D-ROC, pAUC_0.01, PD@PF, AUPR, R_new
├── scripts/
│   ├── run_sota_benchmarks.py        # 15-scene benchmark across classical & 2022–2025 SOTA
│   ├── run_tip_synthetic_study.py    # 5-seed controlled synthetic confounder & SNR study
│   ├── run_tip_multiseed_and_ablation.py  # Engine-E no-probe ablation, 3-seed deep std, external scenes
│   ├── generate_ieee_schematics.py   # 3D isometric Times New Roman schematic diagrams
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
Verifies Proposition 1 finite-difference accuracy ($<10^{-6}$), Proposition 2 whitened drift bounds, Proposition 3 rank retention over all 254 nondegenerate binary labelings at $N=8$, and deep-detector $w=\text{None} \equiv w=\mathbf{1}$ parity.

### 3. Datasets
Download the publicly available **ABU (Airport–Beach–Urban)**, **HYDICE Urban**, **San Diego**, and external **Nuance Cri / AVIRIS-2** benchmarks into `data/raw/` and `data/external/` following the SHA-256 checksums in `data/manifest.yaml`.

### 4. Reproduce Key Experiments (0 API Calls via Cached Replay)
```bash
# Controlled synthetic study (5 seeds x confounder ratio & SNR)
python scripts/run_tip_synthetic_study.py

# 15-scene SOTA comparison (LSMAD, KIFD, GAED, LRR-Net, PDBSNet, GT-HAD + PSR)
python scripts/run_sota_benchmarks.py

# Engine-E no-probe ablation (0 API calls), external cross-sensor scenes, & 3-seed deep variance
python scripts/run_tip_multiseed_and_ablation.py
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
