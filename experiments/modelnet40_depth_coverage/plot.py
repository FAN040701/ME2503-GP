"""Render the two ModelNet40 accuracy comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=here / "results.json")
    parser.add_argument("--output", type=Path, default=here / "results.svg")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    accuracy = results["accuracy_pct"]
    panels = [
        ("Add depth at fixed pixel locations",
         ["Projection coordinates", "Same coordinates + depth"], ["U256", "R256"]),
        ("Change point placement at fixed budget",
         ["Uniform random", "Image-plane farthest point", "Single local patch"], ["P256", "F256", "L256"]),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "me2503-modelnet40"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained")
    fig.suptitle("Single-view ModelNet40 classification at 256 points", fontweight="bold", fontsize=13)
    for ax, (title, labels, keys) in zip(axes, panels, strict=True):
        values = [accuracy[key] for key in keys]
        ax.barh(labels, values, color=["#526879", "#176582", "#a44c2c"][:len(values)], height=.52)
        for y, value in enumerate(values):
            ax.text(value + 1.4, y, f"{value:.2f}%", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Object classification accuracy (%)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d9e0e7")
    fig.text(.5, -.025, f"{results['test_objects']:,} held-out objects  |  Mean over three training seeds",
             ha="center", fontsize=8.5)
    metadata = {"Date": None} if args.output.suffix == ".svg" else None
    fig.savefig(args.output, dpi=160, bbox_inches="tight", metadata=metadata, facecolor="white")
    if args.output.suffix == ".svg":
        lines = args.output.read_text().splitlines()
        args.output.write_text("\n".join(line.rstrip() for line in lines) + "\n")


if __name__ == "__main__":
    main()
