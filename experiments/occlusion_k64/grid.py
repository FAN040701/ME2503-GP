"""Verify the frequency-by-severity grid and estimate paired scene-level contrasts."""
import json

import numpy as np

from analyze import HERE, REPO, SEEDS, scores, scene_interval, verified_run


CONDITIONS = {
    "none": ("cell_noise", 0, 0, 0),
    "25_light": ("cell_crop25_light", .25, .10, .30),
    "25_strong": ("cell_crop25_strong", .25, .25, .55),
    "50_light": ("cell_crop50_light", .50, .10, .30),
    "50_strong": ("cell_noise_occlusion", .50, .25, .55),
}


def main():
    meta = np.load(HERE / "results/test_instances.npz")
    base = np.load(REPO / "results/test_predictions.npz")
    for k in ("sequence", "image_id", "instance", "labels"):
        np.testing.assert_array_equal(meta[k], base[k])
    labels = meta["labels"]
    v = np.digitize(meta["visibility"], [.50, .75, .90])
    assert np.bincount(v).tolist() == [553, 882, 964, 3999]
    everything = np.ones(labels.size, dtype=bool)
    subsets = {"macro": (everything, True), "overall": (everything, False),
               "below50": (v == 0, False), "50to75": (v == 1, False),
               "75to90": (v == 2, False), "atleast90": (v == 3, False),
               "object1": (labels == 0, False), "object24": (labels == 23, False)}
    report, correctness = {}, {}
    runtimes = set()
    for condition, (recipe, p, low, high) in CONDITIONS.items():
        obs, val = [], []
        for seed in SEEDS:
            hit, score, run = verified_run(recipe, seed, labels)
            if recipe.startswith("cell_crop"):
                assert run["crop"] == dict(probability=p, minimum=low, maximum=high)
            runtimes.add((run["torch"], run["gpu"]))
            obs.append(hit)
            val.append(score["val_macro_pct"])
        correctness[condition] = np.asarray(obs)
        by_seed = {}
        for key, (mask, macro) in subsets.items():
            by_seed[key] = [scores(hit[mask], labels[mask])["macro_pct" if macro else "oa_pct"]
                            for hit in obs]
        by_seed["validation_macro"] = val
        report[condition] = {"seed_order": SEEDS, "by_seed": by_seed,
                             "mean": {k: np.mean(values) for k, values in by_seed.items()}}
    assert len(runtimes) == 1
    scenes, indices = np.unique(meta["sequence"], return_inverse=True)
    assert len(scenes) == 20
    draws = np.random.default_rng(20261208).integers(20, size=(10000, 20))
    weights = np.array([np.bincount(row, minlength=20) for row in draws])
    comparisons = {f"{k}_vs_none": a - correctness["none"]
                   for k, a in correctness.items() if k != "none"}
    for strength in ("light", "strong"):
        comparisons[f"increase_frequency_{strength}"] = correctness[f"50_{strength}"] - correctness[f"25_{strength}"]
    for rate in (25, 50):
        comparisons[f"increase_strength_{rate}"] = correctness[f"{rate}_strong"] - correctness[f"{rate}_light"]
    comparisons["interaction"] = comparisons["increase_frequency_strong"] - comparisons["increase_frequency_light"]
    contrasts = {}
    for name, per_seed in comparisons.items():
        diff = per_seed.mean(axis=0)
        estimates = {}
        for key, (mask, macro) in subsets.items():
            delta = scores(diff[mask], labels[mask])["macro_pct" if macro else "oa_pct"]
            interval = scene_interval(diff[mask], labels[mask], indices[mask], weights, macro)
            estimates[key] = dict(delta_pp=delta, scene_ci95_pp=interval)
        contrasts[name] = estimates
    selected = max(report, key=lambda k: report[k]["mean"]["validation_macro"])
    result = dict(conditions=report, paired_scene_contrasts=contrasts,
                  selected_by_clean_validation_macro=selected)
    (HERE / "results/grid.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
