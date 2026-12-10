# T-LESS occlusion training with 64 points

We test whether hiding part of the observed surface during training improves recognition on real occluded test views. The preselected primary outcome is instance accuracy on the 553 observations with visible fraction below 0.50. We also measure accuracy in the other three visibility bins and 30-class macro accuracy across all 6,398 observations.

## Results

The [frequency and severity follow-up](grid.md) covers five configurations, paired uncertainty intervals and two illustrated error cases.

Crop training improved recognition in the two lowest visibility bins in all three seeds. When less than half of the object was visible, accuracy rose by 5.12 percentage points (95% paired scene-bootstrap interval +0.98 to +8.51). The largest gain occurred at 50–75% visibility. For nearly complete views, accuracy fell by 3.32 points in the three-seed average.

| Test observations | Count | Matched control | Crop training | Change (pp) | Scene 95% interval (pp) |
|---|---:|---:|---:|---:|---:|
| Visibility <50% | 553 | 18.32% | 23.45% | +5.12 | [+0.98, +8.51] |
| 50% to <75% | 882 | 47.66% | 57.41% | +9.75 | [+2.20, +18.55] |
| 75% to <90% | 964 | 73.44% | 74.31% | +0.86 | [−4.48, +5.98] |
| Visibility ≥90% | 3,999 | 90.37% | 87.06% | −3.32 | [−5.57, −1.07] |
| All, equal weight per class | 6,398 | 76.89% | 78.92% | +2.03 | [+0.48, +3.32] |
| All, equal weight per observation | 6,398 | 75.71% | 75.55% | −0.16 | [−3.05, +2.76] |

Nearly complete views account for 3,999 of the 6,398 observations. Their losses offset the gains on occluded views when pooling all instances. Averaging the 30 class accuracies gives each part equal weight and yields the 2.03-point improvement. Seed-level metrics and unrounded differences are in [comparison.json](results/comparison.json).

![Real visibility bins and paired changes in accuracy](visibility.svg)

## Matched experiment

Both groups use the original compact geometry classifier, 64 points, 12 neighbors for PCA normals, the cleaned 512-point FPS pool, coverage-cell sampling, random rotation and 0–1 mm jitter. For each configuration we train seeds 17, 42 and 73 for 240 epochs at batch size 128, select the checkpoint with the highest clean validation macro accuracy and evaluate it in FP32.

The treatment applies a camera-lateral half-plane crop with probability 0.5 before rotating the cloud. A uniformly sampled direction in camera XY orders the 512 candidates by projection. We remove the first floor(512 × fraction) candidates, with the fraction drawn uniformly from 0.25 to 0.55. The first 64 surviving points in FPS order become anchors. We draw one observed point uniformly from each surviving anchor’s Voronoi cell. Uncropped views use the original coverage sampling. An independent per-epoch random stream supplies the crop so that the two recipes share minibatch order, rotations and jitter. Validation and test use the original fixed FPS inputs. A crop fraction measures removal from an already observed cloud; real BOP visibility measures the visible fraction of the object.

The comparison uses two new runs per seed on the same RTX 5090/PyTorch environment. The published H100 baseline is also included for context. We checked instance identity, order, class labels, all 240 epochs and per-seed accuracy. We compute paired differences on the same test instances after averaging correctness over the three seeds, then resample the 20 scenes 10,000 times. The intervals reflect variation across scenes conditional on the fitted seeds.

## Reproduction

Set `ME2503_DATA_ROOT` to the prepared T-LESS root and `ME2503_RUN_ROOT` to a writable output directory. To run the matched pair for one seed:

```bash
bash experiments/occlusion_k64/run.sh 17 cell_noise_occlusion
bash experiments/occlusion_k64/run.sh 17 cell_noise
```

Repeat for seeds 42 and 73. To recompute the comparison from the included predictions and regenerate the figure:

```bash
python experiments/occlusion_k64/analyze.py
python experiments/occlusion_k64/plot.py
```
