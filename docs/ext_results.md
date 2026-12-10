# TSG-3D Extension Suite & Experimental Results (`me2503_gp/ext`)

This document summarizes the additive extension suite developed under `me2503_gp/ext/` on top of the baseline `ME2503-GP` codebase. All original modules under `me2503_gp/*.py` and baseline artifacts under `results/` remain untouched; every extension experiment uses the same ordered 6,398-instance T-LESS PrimeSense test split (20 scenes, 30 classes) and seeds (`17, 42, 73`).

> **Repository Policy**: Generated figures, slide decks, and report binaries (`deliverables/`, `figures/ext/`, `figures/oral/`, `*.pptx`, `*.pdf`, `*.png`, `*.jpg`, `*.tex`) are excluded via `.gitignore` and shared outside Git to keep repository collaboration clean. All visualization generator scripts remain tracked under `me2503_gp/ext/` and `scripts/acp/`.

## 1. Parity Check Against Main Baseline

Before running extension experiments, the released `tri_ppf_local` (`K=64`, `cell_noise`, `seed=17`) checkpoint was re-evaluated through the extension data pipeline (`results/ext/stage1/parity_geometry64_seed17.json`), yielding **76.95% macro accuracy** (vs. **76.94%** in `results/summary.csv`) over all 6,398 instances.

## 2. Controlled Geometric Information Ladder (`K = 64`)

All rows use identical single-view RGB-D observations and 3 training seeds (`17, 42, 73`):

| Level | Representation | Selector / Recipe | Params | Test Macro (%) | Incremental Gain |
| :--- | :--- | :--- | ---: | ---: | ---: |
| L0-a | 2D angular rays ($U_{64}^{\mathrm{ang}}$) | `uv_2dfps` / `u_rot2d_noise` | 247K | 23.93 ± 0.42 | — |
| L0-b | 1D RMS-radius RBF-SVM (main control) | scalar size | — | 24.82 | +0.89 pp |
| L1 | 2D normalized silhouette ($U_{64}^{\mathrm{norm}}$) | `uv_2dfps` / `u_rot2d_noise` | 247K | 43.15 ± 0.28 | +18.33 pp |
| L2 | Scale-free 3D ($\hat{P}_{64}$ XYZ) | `cc_fps` / `cell_noise` | 247K | 59.19 ± 0.75 | +16.04 pp (depth relief) |
| L2+Geo | Scale-free 3D + 9D Geo ($\hat{P}_{64}$ Geo) | `cc_fps` / `cell_noise` | 247K | 70.54 ± 0.32 | +11.35 pp |
| L3 | Metric 3D ($P_{64}$ XYZ) | `cc_fps` / `cell_noise` | 247K | 71.05 ± 0.03 | +11.86 pp (metric scale) |
| **L4** | **TSG-3D (`tri_ppf_local`, Metric + 9D)** | **`cc_fps` / `cell_noise`** | **247K** | **76.99 ± 0.08** | **+5.94 pp (9D relations)** |
| Ref | `dgcnn_tri_ppf` (`K=64`, 7.3× params) | `cc_fps` / `cell_noise` | 1.81M | 77.29 ± 0.09 | +0.30 pp (CI `[-0.21, +0.82]`) |

## 3. Point Budget Sufficiency (`K ∈ {16, 32, 64, 128, 512}`) & `K = 128` Diagnosis

| Model | `K = 16` | `K = 32` | `K = 64` | `K = 128` | `K = 512` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tri_ppf_local` (247K) | 63.98 ± 1.73 | 73.64 ± 0.78 | **76.99 ± 0.08** | 76.26 ± 0.25 | 72.71 ± 0.36 (`noise`) |
| `xyz_local` (247K) | 47.63 ± 1.39 | 65.02 ± 0.12 | 71.05 ± 0.03 | 72.31 ± 0.47 | 70.03 ± 0.43 (`noise`) |
| `dgcnn_xyz` (1.81M, `noise`) | — | — | 72.00 ± 0.30 | 74.68 ± 0.14 | 74.68 ± 0.33 |
| 2D silhouette (`u_norm`, 247K) | — | 39.41 ± 0.64 | 43.15 ± 0.28 | 46.15 ± 0.69 | 49.32 ± 0.61 |

- **Peak at `K = 64` (`384 B` fp16, `64×` compression vs. 2,048 pts)**: Outperforms `dgcnn_xyz` at `K = 512` by **+2.31 pp** (10k instance bootstrap 95% CI `[+1.51, +3.10] pp`; 20-scene cluster CI `[+0.81, +3.71] pp`).
- **`K = 128` dip diagnosis**: Increasing the PCA normal neighborhood from `k_n = 12` to `k_n = 24` (`tri_ppf_large_local`) recovers macro accuracy from `76.26%` to **76.56 ± 0.47%**, confirming fixed-`k_n` physical span shrinkage as the cause of high-density local-geometry degradation.

## 4. Point Selector Ablation (`K = 64`, matched `noise` recipe)

| Selector | `xyz_local` Macro (%) | `tri_ppf_local` Macro (%) | Step Delta (9D Geo) | CPU Median (ms) |
| :--- | ---: | ---: | ---: | ---: |
| `random` | 53.22 ± 0.45 | 60.29 ± 0.25 | — | 0.057 |
| `raw_fps` (uncleaned) | 50.64 ± 0.88 | **56.42 ± 0.21** | **−3.88 pp** (CI `[-4.92, -2.82]`) | 0.345 |
| `uv_2dfps` | 52.63 ± 0.43 | — | — | 0.451 |
| `sor_fps` | 60.82 ± 0.19 | 66.40 ± 0.63 | +9.99 pp | 5.703 |
| `cc_fps` (`SOR+CC+FPS`) | 71.19 ± 0.67 | 74.63 ± 0.53 | +8.23 pp | 13.244 |
| `cc_fps` + `cell_noise` | 71.05 ± 0.03 | **76.99 ± 0.08** | +2.36 pp | train-time |

## 5. System Cost, Robustness & Visibility Boundaries

- **H100 Batch-64 Inference (`results/ext/stage1/ext4_cost/ext4_cost_benchmark.json`)**: `tri_ppf_local (K=64)` runs at **0.0327 ms/inst** (`247K` params, `0.94 MB` FP32), **8.0× faster** than `dgcnn_xyz (K=512)` (`0.2609 ms/inst`, `1.81M` params, `6.89 MB`) and **22.8× faster** than `tri_ppf_local (K=512)` (`0.7458 ms/inst`).
- **Normal-SNR Collapse (`results/ext/stage2/ext5_full/ext5_stress_tests.csv`)**: Under isotropic Gaussian noise $\sigma = 2\text{ mm}$, `tri_ppf_local (K=64)` retains **65.44 ± 0.48%**, outperforming `tri_ppf_local (K=512, k_n=12)` (**47.32 ± 3.33%**) by **+18.12 pp**.
- **Real BOP Visibility Stratification (`tri_ppf_local K=64`)**: Instance OA drops monotonically from **90.37%** (`visib ≥ 0.90`, `n = 3,999`) → **72.89%** (`0.75–0.90`, `n = 964`) → **47.51%** (`0.50–0.75`, `n = 882`) → **15.97%** (`visib < 0.50`, `n = 553`).

The [64-point occlusion-training experiment](../experiments/occlusion_k64/README.md) compares training-time half-plane crops against a matched three-seed control on the same real visibility bins.

## 6. 30-CAD Physical Disambiguation Audit & Submodular CGES (`results/ext/stage1/ext6_audit/`)

Auditing all 6,398 real test instances against all 30 T-LESS CAD models at tolerance $\tau = 5.0\text{ mm}$ (ground-truth self-fit median `1.897 mm`):

- **Sister-CAD Paradox (`K = 64` `cc_fps`)**: Among correctly classified instances, **13.89%** (strict max criterion) / **35.83%** (`q95` criterion) remain geometrically compatible with at least one competing CAD model.
- **Submodular CGES (`me2503_gp/ext/cges.py`, GPU greedy `0.0755 ms/inst`)**:
  - At `k = 4`, **`CGES-LabelFree`** reaches **88.65%** zero-ambiguity (matching **`CGES-Oracle` 89.73%**), compared with **31.18%** (`3D-FPS`), **15.68%** (`Random`), and **10.91%** (`Grad Saliency`).
  - Evaluating the coverage-trained `tri_ppf_local (K=64)` classifier zero-shot on `CGES-LabelFree` boundary points drops macro accuracy from **77.00%** to **8.03%**, demonstrating a structural separation between uniform coverage (classification) and extremal boundary evidence (CAD disambiguation).

## 7. Extension Code & Result Index

- **Code (`me2503_gp/ext/`)**: `prepare_ext.py`, `selectors.py`, `download_mirror.py`, `train_ext.py`, `run_ext_4gpu.py`, `eval_stats.py`, `benchmark_cost.py`, `stress_tests.py`, `cges.py`, `geometric_audit.py`, plus figure generators (`make_report_figs.py`, `make_qualitative_figs.py`, `build_oral_pptx_figures.py`, `make_oral_quant_figs.py`).
- **Config & Tests**: `configs/ext_experiments.json`, `tests/test_ext_suite.py`, `scripts/acp/run_stage*.sh`.
- **Verified Outputs (`results/ext/`)**:
  - `stage1/parity_geometry64_seed17.json`
  - `stage1/ext4_cost/ext4_cost_benchmark.json` & `ext4_cost_models.csv`
  - `stage1/ext6_audit/ext6_geometric_audit.json`
  - `stage2/ext_runs/ext_summary.csv` & `ext_test_metrics.json` (63 runs)
  - `stage2/ext0_unified/ext0_stats.json`, `ext0_per_class.csv`, `ext0_confusion_pairs.csv`
  - `stage2/ext5_full/ext5_stress_tests.csv` & `ext5_stress_tests.json`
