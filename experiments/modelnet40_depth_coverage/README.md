# ModelNet40 depth and point coverage controls

These two single-view CAD experiments test how the depth channel and the spatial placement of 256 retained points affect object classification.

![Two ModelNet40 controls showing the change from 76.15% to 82.97% when adding depth, and 82.77%, 83.18%, and 58.73% for random, spread, and local point sampling.](results.svg)

Both controls use 2,468 objects from the official ModelNet40 test split. Each representation or sampling strategy trains a separate PointNet with the same architecture, object splits and training schedule for seeds 11, 23 and 37. Accuracy is object-level top-1, averaged over the three seeds. The paired 95% intervals use 10,000 object bootstrap draws after averaging correctness differences across seeds.

## Fixed pixel locations with and without depth

Each input uses the same 256 foreground rays in the same rendered depth image. The projection coordinates use a fixed scale. The third channel is zero in the projection-only condition and camera depth minus the fixed camera distance in the depth condition. The PointNet input shape matches in both conditions.

| Input | Accuracy | Difference from projection only (95% CI) |
|---|---:|---:|
| Projection coordinates | 76.15% | Reference |
| Same projection coordinates plus depth | **82.97%** | **+6.82 pp** [+5.70, +7.93] |

## Fixed point count with different coverage

The three samplers select 256 XYZ points from the same pool of up to 2,048 candidate rays. Uniform random uses the first 256 rays in the common seeded random ordering. Image-plane farthest-point sampling starts with the first ray and spreads the retained points across the foreground. Local sampling keeps the nearest rays to that same anchor. When the candidate pool has fewer than 256 distinct rays, the sampler repeats retained rays to fill the tensor.

| Sampler | Accuracy | Difference from uniform random (95% CI) |
|---|---:|---:|
| Uniform random | 82.77% | Reference |
| Image-plane farthest point | 83.18% | +0.42 pp [−0.28, +1.12] |
| Single local patch | 58.73% | **−24.04 pp** [−25.77, −22.27] |

Concentrating points in a local patch lowered accuracy by 24.04 percentage points. The farthest-point comparison interval spans zero. The bundled coverage diagnostic reports median normalized nearest-retained-ray RMS distances of 0.01795 for random, 0.01350 for farthest point and 0.23573 for local sampling, expressed as fractions of the image-plane bounding-box diagonal.

The controls use simulated observations from normalized ModelNet40 CAD meshes at a fixed camera pose of 35° azimuth and 25° elevation. The main project evaluates real single-view T-LESS industrial parts with its own input selection and classifier. Each experiment's point count and accuracy apply to its own protocol. [ModelNet40 data source](https://modelnet.cs.princeton.edu/download.html)

## Reproduce

[Download the reproduction bundle](reproducibility.zip?raw=1). It contains 15 sets of saved predictions, corresponding model checkpoints and run metadata, split and sampling records, and the rendering and training source. The ModelNet40 archive is obtained separately from Princeton.

Recompute the published metrics directly from saved predictions with Python and NumPy. Run these commands from this directory.

```sh
python verify.py
python plot.py  # requires Matplotlib
```

For full training, extract the bundle into a working directory. The recorded toolchain used Python 3.12 on Apple silicon with PyTorch MPS. Run the following from the extracted directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
clang++ -std=c++17 -O3 -fPIC -shared render.cpp -o render.dylib
clang++ -std=c++17 -O3 -fPIC -shared farthest.cpp -o farthest.dylib
python prepare_remote.py observations --prefix ModelNet40.zip.partial --workers 8
python train.py observations reproduced --epochs 24 --batch-size 96 --mixed-precision --settings U256 R256 P256
python sampling_prepare.py observations sampling --workers 7
python sampling_train.py observations sampling reproduced
```

`prepare_remote.py` downloads byte ranges from the original archive. The prefix may point to an absent file. The bundled `dataset.json` records the original split, camera parameters and exclusion of one training mesh that rendered zero foreground pixels. Clean-view predictions occupy the first row of each run's `test` array. Prediction columns follow the ordered test rows in the manifest.
