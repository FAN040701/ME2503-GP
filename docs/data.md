# Data protocol

## Source

[T-LESS](https://bop.felk.cvut.cz/datasets/#T-LESS) contains industrial objects captured with depth and color sensors. This project uses the PrimeSense depth data and visible masks from the [BOP Hugging Face distribution](https://huggingface.co/datasets/bop-benchmark/tless), fixed at revision `5fd309a04476a842d93abfb584fba9ee7caecdf1`.

| Archive | Bytes | SHA256 |
|---|---:|---|
| `tless_train_primesense.zip` | 2,486,152,818 | `7262fdf0e9de09cf5d051ca108d860c7c5fd563ee58496751e970458c6897ba1` |
| `tless_test_primesense_bop19.zip` | 825,276,992 | `1a18f6bbfb5ac4ced8529f7a35225adfed88c0f62ef38067933e2b541ef1d00b` |

The downloader fetches these two archives (3.31 GB total), supports restart through completed byte-range parts, verifies SHA256, and then removes its assembled part files. During assembly, keep space for both parts and the destination archive. It honors the job's proxy environment. `ME2503_DIRECT_CDN=1` enables direct CDN transfers where that route is configured.

## From depth to observations

1. For training captures, keep every third image (`image_id % 3 == 0`). Read the calibrated depth scale and camera matrix from the BOP camera metadata.
2. Take positive finite depth pixels inside each instance's ground-truth visible mask. Keep depths within 325.734 mm of the instance median.
3. Retain instances with at least 512 valid depth points. Select up to 2,048 pixels using a deterministic permutation seeded from the instance identity's SHA256.
4. Back-project pixels into camera-coordinate XYZ. Subtract the observed cloud centroid and divide by 100 mm. Store float32 coordinates; padding is excluded by valid counts and selection indices.
5. Assign capture groups with `(image_id // 72) % 5 == 2` to validation; other retained training captures form the training split. Retain eligible instances from the official PrimeSense BOP19 test images for test evaluation.

| Split | Instances |
|---|---:|
| Train | 9,744 |
| Validation | 2,782 |
| Test | 6,398 |

There are 30 classes and 20 test scenes. The task uses known object IDs across train, validation and test; the split separates captures and scenes rather than holding out object classes. Counts and per-class support are available in `results/dataset_summary.json`.

## Shared point selection

Statistical outlier removal uses the mean distance to 16 nearest neighbors and a threshold of mean + 2 standard deviations. It falls back to all valid points if fewer than 512 would remain.

The component graph uses eight nearest neighbors and an edge radius equal to three times the median eighth-neighbor distance. If the largest component holds at least 80% of points, a component is removed only when its size is at most 10% of the main component and its closest gap is greater than twice the radius. The filter falls back to the SOR set if fewer than 512 points remain.

Deterministic FPS selects 512 observed points, starting with the point farthest from the observation origin. The first `K` indices supply each fixed-budget input. The selection is label-independent and shared by all models.

## Local files

Set `ME2503_DATA_ROOT` to an absolute path before running commands. The default is `data/` in the checkout. Preparation writes:

```text
data/
  raw/                       # Verified source archives
  processed/
    sequences/               # Resumable per-sequence preprocessing
    train/                   # The same layout for val/ and test/
      xyz.npy                # N × 2048 × 3, float32, 100-mm units
      counts.npy             # Valid count before padding
      labels.npy             # N labels, 0–29
      cc_fps.npy             # N × 512 true observed-point indices
      cc_full.npy            # Retained source indices; padding -1
      instances.json         # Source identities and metadata
      summary.json
```

Run the README preparation commands from the repository root. Training reads only `train` and `val`; the separate evaluation command accepts `val` or `test`. Source archives and processed point clouds stay in local ignored directories. Published arrays in `results/` contain predictions, labels and source instance IDs, with T-LESS attribution.
