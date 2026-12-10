# TSG-3D classroom demo

A local English presentation app for the ME2503 group project. Four interactive modes use nine real T-LESS test instances, the released seed42 checkpoint, and the verified three-seed crop-training results. All JavaScript, CADs, RGB crops, point clouds and model weights are local after installation.

## Start

**Windows:** run `SETUP_WINDOWS.cmd` once with internet access, then double-click `START_DEMO.cmd`. This computer already has the environment prepared; `START_DEMO.cmd` can run immediately.

**macOS / Linux**, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r demo/requirements_demo.txt
cd demo
python app.py
```

Open <http://127.0.0.1:8765>. `python app.py --no-browser --port 8766` selects another local port. Stop the server with Ctrl+C. Python 3.10–3.13 is recommended for the pinned PyTorch 2.7.1 wheel. CUDA and MPS are selected when available; `TSG_DEVICE=cpu` forces CPU. MPS enables PyTorch's CPU fallback for unsupported operations. Windows CPU has been tested; macOS and CUDA remain platform checks for the presenter.

Installation needs internet once. The app and videos then work offline. The app imports the repository's model modules directly; it does not need the training dependencies in `pyproject.toml`. Keep `demo/`, `me2503_gp/`, and `checkpoints/` together when copying it to another computer.

## Presentation controls

| Key / control | Action |
|---|---|
| 1 / 2 / 3 / 4 | Rotation / Noise / Outlier trap / CAD evidence |
| Space | Random input rotation; toggle raw/clean; step CGES budget 1–4 |
| R | Reset the 3D camera |
| Play 75s story | Run the suggested live demonstration |
| Videos | Open the four local backup videos |
| Top-right fullscreen | Fill the projector screen |

Drag either noise viewport to rotate both. All noise values use millimetres. The clean 64 points are the first 64 of the original 512-point FPS order. A fixed 512-point noise draw is shared with its 64-point prefix, so comparisons remain paired.

## What to show

1. **Rotation:** Obj 25, 18 or 29; toggle raw points, normals and the 16-NN graph. Rotate the actual input, inspect measured logit drift, or run 20 random rotations. The coordinate payload is 24,576 B FP32 → 384 B FP16. Inference itself uses FP32.
2. **Noise:** Obj 29 at σ = 2 mm. This case shows about 2.41× larger normal tilt at K=512. Increase to 4 mm to show the dataset-level crossover guidance.
3. **Outlier trap:** Raw FPS includes 22 points removed by SOR+CC. The released seed42 classifier predicts Obj 29, then Obj 26 after cleaning. The same classifier is used for all three selectors.
4. **Evidence / CAD:** Obj 1 has three compatible CADs under q95 with coverage-64. Gradient Top-8 also leaves three. CGES produces six candidates at k=1 and one at k=2; k=4 remains unique. CGES-64 changes the classifier prediction from Obj 1 to Obj 13.
5. **Evidence / Occlusion:** Part 24 changes from Obj 13 to the correct Obj 24 for all three seeds with either crop recipe. Almost fully visible Part 1 changes from correct to Obj 2 under strong cropping for all three seeds.

The live card uses the released checkpoint. The crop comparison is explicitly marked **Verified 3-Seed Evaluation**, from the saved predictions for seeds 17/42/73. Dataset benchmark badges and individual predictions have separate labels.

## Videos and slide placement

| File | Duration / format | Suggested slide |
|---|---|---|
| `videos/demo1_geometry_detective_backup.mp4` | 35s, 1920×1080, 60 fps | 19, first segment |
| `videos/demo2_tless_inspector_backup.mp4` | 75s, 1600×900, 30 fps | 19, second segment |
| `videos/demo3a_compression_64x.mp4` | 16s, 1600×900, 30 fps | 8 |
| `videos/demo3b_cges_disambiguation.mp4` | 16s, 1600×900, 30 fps | 18 |

All files use H.264, yuv420p, fast-start MP4, and no audio. The two short films include PNG first/last frames for posters. Videos record actual UI states with deterministic frame capture; each interactive phase calls the real inference backend. Demo 1 records the team's existing [Geometry Detective](https://li-wenzhan.github.io/geometry-detective-3dv/?stage=1).

In PowerPoint, use **Insert → Video → This Device**, choose the file, set **Start: Automatically**, and enable **Loop until Stopped** for 3A/3B. Set the PNG poster frame. Check playback once on the presentation computer.

The requested `ME2503_TSG3D_Final_Presentation_20min_EN.pptx` was not among the available files. The available `ME2503_TSG3D_Presentation.pptx` has nine slides. Videos are delivered separately for the intended 20-minute deck; the nine-slide source was preserved.

## Data provenance and measured differences from the specification

The bundle is about 2.2 MB and contains all nine requested case IDs. `data/demo_meta.json` records the exact test index, BOP scene/image/instance, visibility, measured predictions, original prediction records, SHA256, and source commit. `scripts/extract_assets.py` is read-only with respect to T-LESS. Original CAD triangles are used for exact distances; only meshes shown in the browser are decimated to at most 4,000 faces.

| Item | Verified implementation |
|---|---|
| Compression Obj 25 | Index 3994, 99.68% visible, geometry seed42 correct and XYZ seed42 wrong; the report's index 129 is incorrect under seed42. |
| Rotation | 60/60 labels preserved; measured FP32 logit drift is around 1e-5–4e-5. It is displayed numerically. |
| Trap | Published index 3959, 22/64 rejected points; fixed seed42 raw prediction is Obj 29, clean prediction Obj 26. |
| CGES | Obj 1: q95 coverage {1,2,3}; strict-max coverage {1}; CGES k=1 {1,4,24,25,27,29}; k=2 {1}. |
| Saliency | Gradients are computed on the actual 64-point seed42 classifier input. The original qualitative figure computed gradients on 512 points. |
| Distance | Exact unsigned point-to-triangle distances; the earlier figure code queried 8,192 sampled surface points. Small differences are expected. |
| 3.7 mm | Dataset-level crossover guidance; the UI recomputes the selected instance and its normals. |
| Runtime | Local CPU timings are measured live. Historical CPU preparation, H100 batch-1, and H100 batch-64 timings are shown separately. |

CAD hypotheses share the **ground-truth pose**. CGES omits the predicted class from the competitor objective; its selection uses no true-class surface filtering. Compatibility still evaluates all 30 CADs. This experiment studies geometric evidence under a known alignment. Recognition takes only the selected point coordinates.

The 8.03% CGES-64 and 88.65% CGES-4 badges are published full-test audit results from the existing sampled-CAD protocol. The bundled exact-surface single-instance audit is a separate calculation. `q95` and strict max impose different tests: adding low-distance points can lower q95 while strict max remains monotone.

## Rebuild and validate

On a machine with the processed T-LESS cache and original BOP archives:

```bash
python demo/scripts/extract_assets.py --data-root "$ME2503_DATA_ROOT" --output /tmp/demo_raw_assets.npz
pip install trimesh rtree fast-simplification
python demo/scripts/build_demo_bundle.py --extract /tmp/demo_raw_assets.npz
```

After starting the app:

```bash
python demo/scripts/verify_demo.py
# Install Playwright in a separate tool environment; point PLAYWRIGHT_PATH to it.
node demo/scripts/verify_browser.cjs
pip install imageio-ffmpeg
python demo/scripts/render_demo3a_compression.py
python demo/scripts/render_demo3b_cges.py
```

Set `CHROME_PATH` to the installed Chrome/Chromium executable on another platform. `render_videos.cjs all` also renders the two backup videos. `qa/` contains machine-readable backend/browser checks, video metadata and visual screenshots.

## Attribution

T-LESS data: Hodaň et al., WACV 2017, BOP distribution revision `5fd309a04476a842d93abfb584fba9ee7caecdf1`, **CC BY 4.0**. Derivations here are cropped RGB/masks, selected depth points, transformed/decimated CADs and exact distance matrices. See the repository's `THIRD_PARTY_NOTICES.md`.

Model and experiment code: [FAN040701/ME2503-GP](https://github.com/FAN040701/ME2503-GP), main `0395a18`, including merged PR #2. The supplied specification mentions PR #3; the fetched repository at build time contained main through PR #2. Demo 1: Wenzhan Li's Geometry Detective page, captured for the group's presentation. Three.js r160 is MIT licensed; the original license is included under `app/static/vendor/`.
