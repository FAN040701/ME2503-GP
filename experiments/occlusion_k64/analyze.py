"""Recreate the paired visibility evaluation using only NumPy and saved predictions."""
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEEDS = (17, 42, 73)
RECIPES = ("cell_noise", "cell_noise_occlusion")


def scores(hit, labels):
    return dict(oa_pct=100 * hit.mean(),
                macro_pct=100 * np.mean([hit[labels == c].mean() for c in np.unique(labels)]))


def scene_interval(diff, labels, scene_index, weights, macro):
    n_classes = 30 if macro else 1
    classes = labels if macro else np.zeros_like(labels)
    key = n_classes * scene_index + classes
    shape = (weights.shape[1], n_classes)
    count = np.bincount(key, minlength=np.prod(shape)).reshape(shape)
    total = np.bincount(key, weights=diff, minlength=np.prod(shape)).reshape(shape)
    n, sums = weights @ count, weights @ total
    present = n > 0
    means = np.divide(sums, n, out=np.zeros_like(sums), where=present)
    keep = present.any(axis=1)
    deltas = means.sum(axis=1)[keep] / present.sum(axis=1)[keep]
    return (100 * np.quantile(deltas, [0.025, 0.975])).tolist()


def verified_run(recipe, seed, labels):
    folder = HERE / "results" / recipe / f"seed{seed}"
    run = json.loads((folder / "summary.json").read_text())
    assert (run["model"], run["budget"], run["recipe"], run["seed"], run["epochs"],
            run["batch_size"], run["status"]) == ("tri_ppf_local", 64, recipe, seed, 240, 128, "complete")
    history = [json.loads(s) for s in (folder / "history.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in history] == list(range(1, 241))
    data = np.load(folder / "test.npz")
    np.testing.assert_array_equal(data["labels"], labels)
    assert data["predictions"].shape == labels.shape
    hit = (data["predictions"] == labels).astype(float)
    result = scores(hit, labels)
    checked = json.loads((folder / "test.json").read_text())
    np.testing.assert_allclose(result["macro_pct"], checked["macro_accuracy"] * 100)
    result["val_macro_pct"] = 100 * json.loads((folder / "val.json").read_text())["macro_accuracy"]
    return hit, result, run


def main():
    meta = np.load(HERE / "results/test_instances.npz")
    published = np.load(REPO / "results/test_predictions.npz")
    for key in ("labels", "image_id", "sequence", "instance"):
        np.testing.assert_array_equal(meta[key], published[key])
    labels = meta["labels"]
    assert len(labels) == 6398 and len(np.unique(labels)) == 30
    hits = {}
    per_seed = {}
    runtimes = set()
    for recipe in RECIPES:
        hits[recipe] = []
        per_seed[recipe] = {}
        for seed in SEEDS:
            hit, result, run = verified_run(recipe, seed, labels)
            runtimes.add((run["gpu"], run["torch"]))
            per_seed[recipe][seed] = result
            hits[recipe].append(hit)
    assert len(runtimes) == 1
    hits["published"] = [published[f"cell_noise__tri_ppf_local__cc_fps__k64__seed{s}"] == labels for s in SEEDS]
    means = {k: np.mean(v, axis=0) for k, v in hits.items()}
    scenes, indices = np.unique(meta["sequence"], return_inverse=True)
    assert len(scenes) == 20
    rng = np.random.default_rng(20261208)
    draws = rng.integers(len(scenes), size=(10000, len(scenes)))
    weights = np.array([np.bincount(row, minlength=len(scenes)) for row in draws])
    v = meta["visibility"]
    bins = np.digitize(v, [0.5, 0.75, 0.9])
    assert np.bincount(bins).tolist() == [553, 882, 964, 3999]
    rows = []
    for name, use, macro in [
        ("all", np.ones(len(v), dtype=bool), True),
        ("all_instances", np.ones(len(v), dtype=bool), False),
        *[(key, bins == i, False) for i, key in enumerate(("<50%", "50–75%", "75–90%", "≥90%"))]
    ]:
        vals = {key: scores(hit[use], labels[use])["macro_pct" if macro else "oa_pct"]
                for key, hit in means.items()}
        delta = means[RECIPES[1]] - means[RECIPES[0]]
        metric = "macro_pct" if macro else "oa_pct"
        by_seed = {seed: scores((a-b)[use], labels[use])[metric]
                   for seed, a, b in zip(SEEDS, hits[RECIPES[1]], hits[RECIPES[0]])}
        rows.append(dict(group=name, metric="macro" if macro else "OA", n=int(use.sum()),
                         **vals, delta_pp=vals[RECIPES[1]]-vals[RECIPES[0]],
                         paired_seed_delta_pp=by_seed,
                         scene_ci95_pp=scene_interval(delta[use], labels[use], indices[use], weights, macro)))
    result = dict(per_seed=per_seed, comparison=rows)
    (HERE / "results/comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
