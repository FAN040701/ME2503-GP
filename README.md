# Geometry-Aware Sparse Point Recognition

**ME2503 Group Project · Recognizing industrial parts with fewer 3D points**

Our compact geometry model recognizes 30 T-LESS industrial parts from **64 observed points** with **76.99% macro accuracy**. It exceeds a **128-point DGCNN baseline by 2.31 percentage points**, using **50% fewer input points** and **86.3% fewer parameters**.

![T-LESS accuracy and point-budget comparisons](figures/comparisons.png)

## Problem

Given a single depth view and an object's visible-instance mask, identify which of 30 known industrial parts is present. We study how much recognition accuracy can be retained or improved when the classifier receives only **32, 64 or 128 XYZ points**. The point budget measures classifier input and transmitted geometry; the depth camera first acquires the observed surface.

The dataset is [T-LESS through the BOP distribution](https://huggingface.co/datasets/bop-benchmark/tless). Our classification protocol uses 9,744 training, 2,782 validation and 6,398 test instances across 20 test scenes. Inputs preserve physical scale. All neural comparisons use the same preprocessing, observed-point selection, optimizer and training schedule.

## Approach

1. **Preserve coverage.** Statistical outlier filtering, conservative component filtering and farthest-point sampling select spatially distributed observed points.
2. **Encode geometric relations.** For each local edge, encode triangle lengths and angle cosines, together with unsigned relations between local surface normals. Normals are estimated from the retained points themselves.
3. **Train on varied representatives.** Coverage-cell sampling chooses a real observed point from each FPS-anchored cell during training. This varies the representatives while retaining spatial coverage.

The compact network has **247,550 parameters**. Its first EdgeConv receives nine geometric features; later layers aggregate learned edge features. The same first-layer geometry module also improves a full-width DGCNN. See [the method definition](docs/method.md).

## Main results

Test macro accuracy, **mean ± sample standard deviation over seeds 17, 42 and 73**. Architecture controls select between the fixed-FPS and coverage training recipes using mean clean validation accuracy. Both recipes and all three seeds appear in the [complete result table](docs/results.md).

| Model | Input points | Parameters | Macro accuracy (%) |
|---|---:|---:|---:|
| PointNet, with both T-Nets | 64 | 3,468,903 | 62.96 ± 1.48 |
| PointNet++ SSG / kNN adaptation | 64 | 1,473,118 | 69.42 ± 0.07 |
| DGCNN XYZ | 64 | 1,807,006 | 72.00 ± 0.30 |
| DGCNN XYZ | 128 | 1,807,006 | 74.68 ± 0.14 |
| **Compact geometry + coverage** | **64** | **247,550** | **76.99 ± 0.08** |
| **DGCNN + geometry + coverage** | **64** | **1,807,198** | **77.29 ± 0.09** |

Three complementary comparisons explain the gain:

- **Matched compact backbone:** 71.05% → **76.99%** at 64 points, a **+5.94 pp** improvement over XYZ with the same coverage recipe.
- **Transfer to DGCNN:** 71.87% → **77.29%** at 64 points, a **+5.42 pp** improvement with the same coverage recipe and only 192 additional parameters.
- **Smaller point budget:** 32-point compact geometry reaches **73.64%**, exceeding the 128-point compact XYZ control's **72.31%** with **75% fewer input points**.

For the 64-point compact geometry model, a fixed random 3D rotation of each retained test point cloud preserves **100% of predictions** across all three seeds.

## Supplementary ModelNet40 controls

The [depth and point coverage experiments](experiments/modelnet40_depth_coverage/) vary the depth channel and point placement at a fixed 256-point budget, with results and a reproduction bundle.

## Quick start

```bash
git clone https://github.com/FAN040701/ME2503-GP.git
cd ME2503-GP
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Verify published metrics directly from bundled per-instance predictions.
python -m me2503_gp.verify_results
```

The repository includes **three compact 64-point checkpoints**, **69 neural-run results**, **two classical controls**, per-instance test predictions, validation recipe choices and rotation checks. Metric verification needs only NumPy and does not download the dataset.

For your own already selected `N × 64 × 3` point arrays in millimetres:

```bash
python -m me2503_gp.predict \
  --checkpoint checkpoints/geometry64_seed17.pt \
  --input selected_points.npy --units mm --device cpu
```

The output contains object IDs 1–30 and zero-based labels. [Data preparation](docs/data.md) explains the depth, mask, scale and selection conventions.

## Reproduce the study

```bash
export ME2503_DATA_ROOT="$PWD/data"
export ME2503_RUN_ROOT="$PWD/runs"

# Resumable, SHA256-verified download of the two required depth archives.
python -m me2503_gp.download --workers 8
python -m me2503_gp.prepare --kind train --workers 8
python -m me2503_gp.prepare --kind test --workers 8
for split in train val test; do
  python -m me2503_gp.select --split "$split" --workers 8
done

# Reproduce the main method for all three seeds; interrupted training resumes.
python -m me2503_gp.run_panel \
  --model tri_ppf_local --budget 64 --recipe cell_noise --device cuda:0

# Evaluate a released checkpoint on the prepared test split.
python -m me2503_gp.evaluate \
  --checkpoint checkpoints/geometry64_seed17.pt \
  --split test --device cuda:0 --output runs/geometry64_seed17_test.json

# Render the public comparisons from the bundled metrics.
python -m me2503_gp.plot_results
```

[Reproducibility details](docs/reproducibility.md) cover the full panel, resume behavior, classical controls, recorded runtime and numerical portability checks. Training uses CUDA with BF16; final evaluation uses FP32. These are model comparisons under our shared T-LESS classification protocol.

## Repository contents

| Directory | Contents |
|---|---|
| `me2503_gp/` | Data preparation, geometry features, models, training, inference and evaluation |
| `configs/` | All 69 released neural configurations |
| `checkpoints/` | Three compact 64-point models and SHA256 manifest |
| `results/` | Per-seed metrics, per-instance predictions, validation choices and verification |
| `figures/` | Publication figures in PNG and PDF |
| `docs/` | Method, data protocol, full results and reproduction instructions |
| `environment/` | Exact versions recorded during the experiments |

## References and attribution

The project builds on [PointNet](https://arxiv.org/abs/1612.00593), [PointNet++](https://arxiv.org/abs/1706.02413), [DGCNN](https://arxiv.org/abs/1801.07829), [Triangle-Net](https://arxiv.org/abs/2003.00856) and [PPFNet](https://arxiv.org/abs/1802.02669). Our contribution is the evaluated combination of selected-point geometry and coverage augmentation for compact industrial-part recognition, including a transferable first-layer module.

PointNet code is adapted from [yanx27/Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch). DGCNN follows [WangYueFt/dgcnn](https://github.com/WangYueFt/dgcnn). Upstream MIT notices are retained. See [third-party notices](THIRD_PARTY_NOTICES.md) for code and T-LESS data attribution.
