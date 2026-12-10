"""Measure PCA support radii on the same 6,398 fixed test inputs used at evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("processed_test", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    xyz = np.load(args.processed_test / "xyz.npy", mmap_mode="r")
    fps = np.load(args.processed_test / "cc_fps.npy", mmap_mode="r")
    assert len(xyz) == len(fps) == 6398
    measurements = []
    for budget in (64, 128):
        radii = []
        for start in range(0, len(xyz), 32):
            rows = np.arange(start, min(start + 32, len(xyz)))
            points = xyz[rows[:, None], fps[rows, :budget]].astype(np.float64)
            distances = np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1)
            diagonal = np.arange(budget)
            distances[:, diagonal, diagonal] = np.inf
            nearest = np.partition(distances, (11, 23), axis=-1)
            radii.append(nearest[:, :, [11, 23]] * 100.0)
        radii = np.concatenate(radii, axis=0)
        for column, neighbors in enumerate((12, 24)):
            values = radii[..., column]
            measurements.append(dict(points=budget, neighbors=neighbors,
                                     anchors=values.size, median_mm=float(np.median(values)),
                                     p25_mm=float(np.percentile(values, 25)),
                                     p75_mm=float(np.percentile(values, 75))))
    args.output.write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    main()
