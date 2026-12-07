# Reproduction and verification

## Recorded experiment

The results were produced with Python 3.10.12, NVIDIA PyTorch `2.3.0a0+6ddf5cf85e.nv24.04`, CUDA 12.4, cuDNN 9.1 and an H100 80 GB. Exact runtime metadata is in `environment/recorded_runtime.json`. The [NVIDIA PyTorch 24.04 release](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-24-04.html) describes the corresponding framework release. The package dependencies support installing the code in a separate environment; the recorded runtime identifies the configuration used for the reported results.

Every neural fit uses 240 epochs, batch size 128, AdamW with initial learning rate 0.0015 and weight decay 0.0001, and cosine decay to 0.00001. Training and checkpoint-selection validation use BF16 autocast. Final metrics use FP32 and evaluation batch size 64. The checkpoint with highest validation macro accuracy is selected, retaining the earliest epoch on an exact tie. Seeds are 17, 42 and 73. An independent augmentation generator aligns minibatch order and augmentation randomness across architectures within each recipe.

The release collects a continued experimental study on the same T-LESS test split used during project development. Checkpoints are selected on validation; the added architecture controls choose their training recipe by three-seed mean FP32 clean validation accuracy. `results/validation_recipe_choices.json` records those choices, and both recipes remain available in the result table.

## Run the complete panel

After preparing the data:

```bash
python -m me2503_gp.run_panel --dry-run
python -m me2503_gp.run_panel --device cuda:0
```

The configuration contains 23 model/recipe/budget combinations × 3 seeds = 69 fits. Filters `--model`, `--budget` and `--recipe` select a subset. A fit directory has `run.json`, `history.jsonl`, `best.pt`, `last.pt` and `summary.json`. Output roots are controlled by `ME2503_RUN_ROOT`.

Training saves model, optimizer, scheduler and CPU/CUDA RNG state every 10 epochs and at completion. Rerunning the same command restores the latest atomic snapshot and trims any newer history rows. Finished runs are skipped. Keep the same seed, epoch budget, batch size and recipe when resuming. Filesystem locks prevent concurrent writers to one fit.

Evaluate a newly trained model:

```bash
python -m me2503_gp.evaluate \
  --checkpoint runs/cell_noise/tri_ppf_local/cc_fps/k64/seed17/best.pt \
  --split test --device cuda:0 --output runs/reproduced_seed17.json
```

For the retained-point rotation check, add `--rotate`. Rotations use NumPy seed 60041, exactly as in the released experiment. To reproduce the classical controls:

```bash
python -m me2503_gp.classical --stage train
python -m me2503_gp.classical --stage test
```

Both SVM controls use training-fitted standardization and an RBF kernel. The validation grid is `C ∈ {1,10,100}` and `gamma ∈ {scale,0.01,0.1,1}`. Maximum validation macro accuracy selects the configuration, with the earliest grid entry breaking exact ties. The estimator is deterministic, so each selected control has one test result.

## Verify published results without training

```bash
python -m me2503_gp.verify_results
```

This recomputes class accuracies, overall accuracy and macro accuracy for all 69 neural runs, two SVM controls and 12 retained-point rotation runs from their bundled predictions. It also checks the three-seed means, sample standard deviations, prediction agreement after rotation and published weight hashes.

`results/portability_checks.json` records comparison of this standalone package to the experimental implementation: identical initialized weights and FP32 logits for all eight model types, an identical training epoch-loop AST, exact selector replay on 30 observations across the three splits, and identical full-test predictions for every released checkpoint (3 × 6,398 examples).

`results/provenance.json` retains source checkpoint and prediction hashes for each run. `checkpoints/manifest.json` records the exported checkpoints and their expected scores. Exported checkpoints contain model parameters and compact configuration metadata; optimizer state is generated locally when training.

## Prediction-array schema

`results/test_predictions.npz` contains:

- `labels`: zero-based ground truth, shape `(6398,)`.
- `sequence`, `image_id`, `instance`: BOP source identity fields in matching order.
- One prediction vector per key, e.g. `cell_noise__tri_ppf_local__cc_fps__k64__seed17`.

Each metric JSON record identifies its model, recipe, point budget and seed. Macro accuracy is the unweighted mean of the 30 class recalls; overall accuracy is the fraction of correctly classified instances. Reported ± values describe the sample standard deviation across the three training seeds.
