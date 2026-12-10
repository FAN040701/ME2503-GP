"""Generate the slide summarizing differences against the no-crop control."""
import json
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from analyze import HERE

data = json.loads((HERE / "results/grid.json").read_text())["conditions"]
keys = ["below50", "50to75", "75to90", "atleast90", "macro", "overall"]
conditions = ["25_light", "25_strong", "50_light", "50_strong"]
values = np.array([[data[c]["mean"][k] - data["none"]["mean"][k] for k in keys] for c in conditions])
limit = max(1, np.abs(values).max())
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "occlusion-grid"})
fig, ax = plt.subplots(figsize=(9.4, 3.6))
colors = LinearSegmentedColormap.from_list("gains", ["#9e4934", "#f7f7f5", "#006c65"])
ax.imshow(values, cmap=colors, vmin=-limit, vmax=limit, aspect="auto")
for (i, j), delta in np.ndenumerate(values):
    ax.text(j, i, f"{delta:+.2f}", ha="center", va="center",
            color="white" if abs(delta) > .65 * limit else "#15272b", fontsize=11)
ax.set_xticks(range(len(keys)), ["<50%", "50–75%", "75–90%", "≥90%", "Class avg.", "All instances"])
ax.set_yticks(range(4), ["25% · light", "25% · strong", "50% · light", "50% · strong"])
ax.set_ylabel("Crop probability and strength")
ax.tick_params(length=0, pad=6)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.axvline(3.5, color="white", lw=3)
fig.subplots_adjust(left=.20, right=.98, top=.82, bottom=.23)
fig.text(.2, .91, "Change in accuracy vs. no crop (percentage points)", fontsize=15, weight="bold")
fig.text(.2, .05, "First four columns group real test views by visibility. Light removes 10–30% of candidates; strong removes 25–55%.", fontsize=9)
out = HERE / "grid.svg"
fig.savefig(out, metadata={"Date": None})
lines = out.read_text(encoding="utf-8").splitlines()
out.write_bytes(("\n".join(line.rstrip() for line in lines) + "\n").encode("utf-8"))
