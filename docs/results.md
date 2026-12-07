# T-LESS experimental results

## Full sparse-input comparison

Test macro accuracy in percent. Each row contains all three training seeds. `noise` uses fixed FPS representatives; `cell_noise` uses coverage-cell representatives. Both apply the same random rotations and 0–1 mm jitter. All rows use CC + FPS preprocessing.

| Model | Recipe | Points | Seed 17 | Seed 42 | Seed 73 | Mean ± SD |
|---|---|---:|---:|---:|---:|---:|
| `dgcnn_tri_ppf` | `cell_noise` | 64 | 77.39 | 77.24 | 77.24 | 77.29 ± 0.09 |
| `dgcnn_tri_ppf` | `noise` | 64 | 74.87 | 75.01 | 74.53 | 74.80 ± 0.25 |
| `dgcnn_xyz` | `cell_noise` | 64 | 71.90 | 72.00 | 71.72 | 71.87 ± 0.14 |
| `dgcnn_xyz` | `cell_noise` | 128 | 75.59 | 74.31 | 74.17 | 74.69 ± 0.78 |
| `dgcnn_xyz` | `noise` | 64 | 72.32 | 71.92 | 71.74 | 72.00 ± 0.30 |
| `dgcnn_xyz` | `noise` | 128 | 74.82 | 74.66 | 74.55 | 74.68 ± 0.14 |
| `pointnet2_knn` | `cell_noise` | 64 | 69.49 | 69.44 | 69.22 | 69.38 ± 0.14 |
| `pointnet2_knn` | `noise` | 64 | 69.48 | 69.34 | 69.43 | 69.42 ± 0.07 |
| `pointnet_full` | `cell_noise` | 64 | 63.99 | 63.63 | 61.26 | 62.96 ± 1.48 |
| `pointnet_full` | `noise` | 64 | 64.32 | 61.82 | 61.02 | 62.39 ± 1.72 |
| `ppf_local` | `cell_noise` | 64 | 77.30 | 76.67 | 76.87 | 76.94 ± 0.32 |
| `tri_local` | `cell_noise` | 64 | 73.61 | 74.15 | 72.32 | 73.36 ± 0.94 |
| `tri_local` | `noise` | 64 | 71.74 | 71.87 | 72.66 | 72.09 ± 0.50 |
| `tri_ppf_local` | `cell_noise` | 32 | 73.54 | 74.47 | 72.91 | 73.64 ± 0.78 |
| `tri_ppf_local` | `cell_noise` | 64 | 76.94 | 76.95 | 77.08 | 76.99 ± 0.08 |
| `tri_ppf_local` | `cell_noise` | 128 | 76.46 | 76.33 | 75.99 | 76.26 ± 0.25 |
| `tri_ppf_local` | `noise` | 64 | 74.99 | 74.03 | 74.88 | 74.63 ± 0.53 |
| `tri_ppf_local` | `noise` | 128 | 75.45 | 74.87 | 74.00 | 74.77 ± 0.73 |
| `xyz_local` | `cell_noise` | 32 | 65.09 | 65.09 | 64.88 | 65.02 ± 0.12 |
| `xyz_local` | `cell_noise` | 64 | 71.08 | 71.02 | 71.06 | 71.05 ± 0.03 |
| `xyz_local` | `cell_noise` | 128 | 71.78 | 72.69 | 72.45 | 72.31 ± 0.47 |
| `xyz_local` | `noise` | 64 | 71.06 | 71.91 | 70.59 | 71.19 ± 0.67 |
| `xyz_local` | `noise` | 128 | 71.03 | 72.20 | 70.96 | 71.40 ± 0.70 |

## Classical geometry controls

Both controls use 64 selected points and validation-selected RBF SVM settings.

| Features | Dimensions | Test macro accuracy (%) |
|---|---:|---:|
| RMS radius | 1 | 24.82 |
| Distance and covariance statistics | 21 | 62.17 |

The compact learned geometry model achieves **76.99%**, compared with **62.17%** for the 21-dimensional geometry-statistics SVM. Local learned relations add useful information beyond aggregate shape statistics.

## Paired gains across training seeds

| Comparison | Seed 17 gain (pp) | Seed 42 gain (pp) | Seed 73 gain (pp) | Mean gain (pp) |
|---|---:|---:|---:|---:|
| Compact geometry 64 vs DGCNN XYZ 128 | +2.12 | +2.29 | +2.54 | +2.31 |
| Compact geometry vs compact XYZ, 64 points | +5.86 | +5.93 | +6.03 | +5.94 |
| DGCNN geometry vs DGCNN XYZ, 64 points | +5.49 | +5.25 | +5.51 | +5.42 |
| Compact geometry 32 vs compact XYZ 128 | +1.76 | +1.78 | +0.46 | +1.33 |
| Compact geometry vs triangle-only, 64 points | +3.33 | +2.80 | +4.76 | +3.63 |

## Rotation check

A deterministic random SO(3) rotation is applied to each already selected 64-point test input. These models all use the coverage training recipe. Agreement is the fraction of predictions identical to the corresponding clean input, averaged across seeds.

| Model | Rotated macro accuracy (%) | Agreement with clean predictions (%) |
|---|---:|---:|
| `xyz_local` | 70.98 ± 0.36 | 89.52 |
| `tri_ppf_local` | 76.99 ± 0.08 | 100.00 |
| `dgcnn_xyz` | 71.79 ± 0.61 | 87.60 |
| `dgcnn_tri_ppf` | 77.30 ± 0.07 | 99.98 |

## Result files

- [Summary CSV](../results/summary.csv): mean, sample SD and each seed.
- [Test records](../results/test_metrics.json): all 69 neural runs, including per-class accuracy.
- [Validation records](../results/validation_metrics.json) and [recipe choices](../results/validation_recipe_choices.json).
- [Test predictions](../results/test_predictions.npz): every released neural run on the same ordered test instances.
- [Portability verification](../results/portability_checks.json): standalone code and released checkpoint checks.

Run `python -m me2503_gp.verify_results` to independently recompute the published metrics from the prediction arrays.
