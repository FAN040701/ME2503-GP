"""Plot the change in real test accuracy with paired scene-bootstrap intervals."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "occlusion-k64"})
rows = [row for row in json.loads((here / "results/comparison.json").read_text())["comparison"]
        if row["group"] not in ("all", "all_instances")]
fig, ax = plt.subplots(figsize=(7.4, 3.25), layout="constrained")
ax.axvline(0, lw=1, color="0.65")
for i, row in enumerate(rows):
    lo, hi = row["scene_ci95_pp"]
    change = row["delta_pp"]
    ax.plot([lo, hi], [i, i], lw=2, color="#147a74")
    ax.scatter(change, i, color="#147a74", s=42, zorder=3)
    ax.annotate(f"{change:+.1f}", (change, i), xytext=(0, 6),
                textcoords="offset points", ha="center", fontsize=9)
ax.set_yticks(np.arange(len(rows)), [f"{r['group']}   (n={r['n']:,})" for r in rows])
ax.set_ylim(len(rows)-0.55, -0.55)
ax.set_ylabel("Visible fraction")
ax.set_xlabel("Change in accuracy (percentage points), with 95% scene-bootstrap intervals")
ax.set_title("Effect of training-time occlusion on real test views", loc="left")
ax.spines[["right", "top", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
output = here / "visibility.svg"
fig.savefig(output, metadata={"Date": None})
lines = output.read_text(encoding="utf-8").splitlines()
output.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))
