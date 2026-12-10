"""Draw two paired errors using fixed FPS inputs and the original test identities."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze import HERE, SEEDS


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--processed-test", type=Path)
    source.add_argument("--sample-cache", type=Path)
    args = parser.parse_args()
    meta = np.load(HERE / "results/test_instances.npz")
    results = HERE / "results"
    baseline, strong = [
        np.stack([np.load(results / recipe / f"seed{s}/test.npz")["predictions"] for s in SEEDS]) + 1
        for recipe in ("cell_noise", "cell_noise_occlusion")
    ]
    v = meta["visibility"]
    cases = [(1, baseline, strong, v >= .90), (24, strong, baseline, v < .75)]
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "occlusion-examples"})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.1))
    for ax, (obj, correct, wrong, vis) in zip(axes, cases):
        candidates = np.flatnonzero((meta["labels"] == obj - 1) & vis & (correct == obj).all(0)
                                    & (wrong != obj).all(0) & (wrong == wrong[0]).all(0))
        common_error = np.bincount(wrong[0, candidates]).argmax()
        subgroup = candidates[wrong[0, candidates] == common_error]
        i = subgroup[np.argsort(v[subgroup], kind="stable")[len(subgroup)//2]]
        if args.processed_test:
            directory = args.processed_test
            n = np.load(directory / "counts.npy")[i]
            xyz = np.load(directory / "xyz.npy", mmap_mode="r")[i, :n]
            idx = np.load(directory / "cc_fps.npy", mmap_mode="r")[i, :64]
        else:
            data = np.load(args.sample_cache)
            xyz, idx = data[f"xyz{i}"], data[f"fps{i}"]
        assert idx.size == 64 and len(np.unique(idx)) == 64 and idx.max() < len(xyz)
        xy = xyz[:, :2] * 100
        ax.scatter(*xy.T, color="#b9c9cc", s=2, linewidths=0)
        ax.scatter(*xy[idx].T, color="#08675b", s=13, linewidths=0)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_axis_off()
        ax.set_title(f"Part {obj}   ·   {v[i]:.0%} visible", loc="center", weight="bold")
        ax.text(.5, -.10, f"Predicted part: {baseline[0,i]} → {strong[0,i]}",
                transform=ax.transAxes, ha="center", fontsize=11)
    fig.suptitle("How predictions changed after strong crop training", x=.5, y=.99, fontsize=14)
    fig.subplots_adjust(top=.80, bottom=.24, wspace=.24)
    fig.text(.5, .04, "Gray: observed point pool     Green: 64 classifier inputs     Camera XY view",
             ha="center", fontsize=9)
    out = HERE / "examples.svg"
    fig.savefig(out, metadata={"Date": None})
    lines = out.read_text(encoding="utf-8").splitlines()
    out.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
