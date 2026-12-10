# How often and how strongly to crop a 64-point training view

The study compares a no-crop control with a 2 × 2 factorial experiment. Crop probability is 25% or 50% per training view. The light treatment removes 10–30% of the observed 512-point pool; the strong treatment removes 25–55%. Each cropped input contains 64 points from the surviving surface. All runs use the same compact geometry classifier and the same three seeds (17, 42 and 73).

We reused the six runs for the no-crop and 50%-strong conditions and trained the other nine configurations on the same RTX 5090 environment. The clean validation macro accuracy selects the checkpoint per seed. To choose a single configuration across all five candidates, we also use the three-seed mean of that validation metric. The real test bins describe how the configurations performed at different visibility levels. This experiment extends an analysis of these same test scenes.

## Results

| Crop probability and strength | Validation macro | Test macro | Test overall | <50% visible | 50–75% | 75–90% | ≥90% |
|---|---:|---:|---:|---:|---:|---:|---:|
| No crop | **88.20** | 76.89 | 75.71 | 18.32 | 47.66 | 73.44 | **90.37** |
| 25% light | 88.15 | **79.44** | **76.96** | 20.74 | 57.86 | 77.94 | 88.71 |
| 25% strong | 88.10 | 78.25 | 75.02 | **23.45** | 54.16 | 73.51 | 87.11 |
| 50% light | 88.07 | 79.32 | 76.45 | 20.13 | **58.05** | **78.11** | 87.89 |
| 50% strong | 87.54 | 78.92 | 75.55 | **23.45** | 57.41 | 74.31 | 87.06 |

Values are percentages averaged over three seeds. The real test bins contain 553, 882, 964 and 3,999 observations. Macro accuracy gives each of the 30 parts equal weight; overall and binned accuracies give equal weight to each observation.

At 25% crop probability, increasing the removed fraction from light to strong raises accuracy on heavily occluded views by 2.71 percentage points (paired scene 95% interval +1.49 to +4.08), and lowers accuracy on nearly complete views by 1.60 points (−2.31 to −0.82). At strong severity, doubling crop probability leaves the three-seed mean on heavily occluded views at 23.45% (difference 0.00 points; interval −1.62 to +1.56).

The clean-validation selection rule picks the no-crop control. The best observed test macro score belongs to 25%-light, up 2.55 points against that control (+1.38 to +3.73). Its lead over 50%-light is 0.12 points; the interval for 50%-light minus 25%-light spans −0.56 to +0.36. Among the four crop configurations, 25%-light also has the highest mean clean validation score.

Part 1 accuracy with 25%-light is 68.29%, compared with 58.46% for 50%-strong and 83.73% for the control. Part 24 reaches 80.03% with 25%-light, 83.51% with 50%-strong and 64.58% with the control. The [per-seed scores and paired contrasts](results/grid.json) include both classes and all four visibility bins.

![Test accuracy changes across the four crop settings](grid.svg)

## Case examples

![Two examples of correct and incorrect predictions on the same 64 points](examples.svg)

Both examples compare the original no-crop control with 50%-strong training. We considered near-complete observations of part 1 that changed from correct to incorrect, and observations below 75% visibility of part 24 that changed from incorrect to correct. We required all three seeds in each treatment to agree, selected the most frequent wrong label in each subset, and plotted the upper median visibility example among those observations. The plots project observed camera X and Y; green points show the classifier input.

## Reproduction

The training commands follow [the original experiment](README.md#reproduction). Pass one of `cell_crop25_light`, `cell_crop25_strong`, or `cell_crop50_light` to `run.sh` for each seed. Run these from the repository root to verify the saved predictions, compute the factorial contrasts and regenerate the figures:

```bash
python experiments/occlusion_k64/grid.py
python experiments/occlusion_k64/plot_grid.py
python experiments/occlusion_k64/examples.py --processed-test "$ME2503_DATA_ROOT/processed/test"
```
