# 75-second live walkthrough

Run the app, select full screen, and press **Play 75s story**. The following lines match the automatic sequence. Keep the four backup videos in the same folder for offline playback.

| Time | Screen | Suggested words |
|---|---|---|
| 0–13s | Rotation | “This is a real T-LESS depth view. We keep 64 spatially distributed points and describe their local geometry. The coordinate payload falls to 384 bytes. Rotating the actual input preserves the class prediction.” |
| 13–28s | Noise | “At the same physical noise level, 512 points form smaller neighborhoods. Here their estimated normals tilt about 2.4 times more. The useful point budget depends on the sensor noise.” |
| 28–41s | Trap | “Raw FPS spends 22 of its 64 samples on points removed by cleaning. The fixed model misclassifies the part. Clean coverage restores the correct prediction.” |
| 41–63s | CAD evidence | “Recognition and geometric exclusion ask different questions. Coverage and saliency still admit sister parts under the q95 test. CGES chooses complementary witnesses. Two points already leave one CAD in this case. But feeding 64 CGES points to the classifier changes the prediction.” |
| 63–75s | Occlusion | “Crop training recovers this partial view in all three seeds. The next, nearly complete view shows the cost: strong cropping turns three correct predictions into three errors. We need to balance partial-view robustness and clean-view accuracy.” |

## Questions the audience may ask

- **Does 64× mean 64× fewer points?** The point count falls from 2,048 to 64, a factor of 32. FP32 → FP16 coordinate storage supplies the other factor of two. The classifier runs in FP32.
- **Is the input rotation just a camera orbit?** The Random SO(3) button transforms the actual input coordinates and recomputes logits. Dragging the viewport changes only the viewing camera.
- **Does the live demo run the crop-trained checkpoints?** It replays the saved, verified test predictions for three seeds. The baseline inference card uses the released seed42 model.
- **Do two CGES points solve every instance?** They suffice for this selected exact-surface example at 5 mm. The published full-test audit reports 88.65% uniqueness at four points under its sampled-CAD protocol.
- **Does CAD disambiguation estimate pose?** The audit uses the ground-truth pose to isolate the evidence-selection question. The alignment assumption is shown in the interface.
- **Does 3.7 mm automatically switch models?** It displays engineering guidance derived from the dataset-level comparison. This app computes the selected instance's point classifier and normals.
- **Why is the raw trap prediction Obj 29 here?** All selectors here feed the same released seed42 classifier. The report's original illustration used a separately trained raw-FPS model and different seed setup.

## Before class

1. Run `START_DEMO.cmd` on the Windows presentation computer, or `python app.py` in its prepared environment.
2. Press 1–4 and try Space / R. Use Obj 29 for the noise comparison.
3. Open Videos and play a clip with the network disconnected.
4. Insert 3A / 3B into the intended 20-minute deck, on slides 8 / 18. Enable automatic, silent, looping playback.
5. Test PowerPoint full-screen playback on the actual presentation computer and check the labels from the back of the room.

The software tests cover local browser operation and MP4 decoding. Physical projector readability, macOS operation, and PowerPoint playback on the eventual presentation computer remain rehearsal checks.
