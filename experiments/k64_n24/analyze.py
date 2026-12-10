"""Verify the new runs and compare the four conditions on identical instances."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository.resolve()))
    from me2503_gp.ext.eval_stats import _paired_bootstrap_scene_cluster

    base = np.load(args.repository / "results/test_predictions.npz")
    ids = np.load(args.artifacts / "reference/ids.npz")
    for key in ("sequence", "image_id", "instance", "labels"):
        np.testing.assert_array_equal(ids[key], base[key])
    labels = base["labels"]
    assert len(labels) == 6398 and len(np.unique(labels)) == 30
    old = json.loads((args.repository / "results/ext/stage2/ext_runs/ext_test_metrics.json").read_text())
    old_macro = {r["seed"]: r["macro_accuracy"] for r in old["records"]
                 if r["model"] == "tri_ppf_large_local" and r["budget"] == 128}
    correct, table = {}, {}
    for budget in (64, 128):
        for neighbors in (12, 24):
            group = (budget, neighbors)
            by_seed, per_instance = {}, []
            for seed in (17, 42, 73):
                if neighbors == 12:
                    preds = base[f"cell_noise__tri_ppf_local__cc_fps__k{budget}__seed{seed}"]
                else:
                    if budget == 64:
                        folder = args.artifacts / f"seed{seed}"
                        saved = json.loads((folder / "summary.json").read_text())
                        assert saved["status"] == "complete" and saved["epochs"] == 240
                        assert saved["seed"] == seed and saved["budget"] == 64
                        assert saved["model"] == "tri_ppf_large_local" and saved["recipe"] == "cell_noise"
                        assert saved["selector"] == "cc_fps" and saved["input_mode"] == "metric_xyz"
                        assert saved["batch_size"] == 128 and "5090" in saved["gpu"]
                        history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
                        assert [row["epoch"] for row in history] == list(range(1, 241))
                        data = np.load(folder / "test_predictions.npz")
                        reference = saved["test_macro_fp32"]
                    else:
                        data = np.load(args.artifacts / f"reference/k128_n24_s{seed}.npz")
                        reference = old_macro[seed]
                    np.testing.assert_array_equal(data["labels"], labels)
                    preds = data["predictions"]
                assert preds.shape == labels.shape
                hit = preds == labels
                macro = np.mean([hit[labels == c].mean() for c in range(30)])
                if neighbors == 24:
                    np.testing.assert_allclose(macro, reference, atol=1e-10, rtol=0)
                per_instance.append(hit)
                by_seed[seed] = 100 * macro
            correct[group] = np.mean(per_instance, axis=0)
            values = list(by_seed.values())
            table[f"K{budget}_n{neighbors}"] = dict(seeds=by_seed, mean_pct=np.mean(values),
                                                     sample_sd_pp=np.std(values, ddof=1))

    gain64 = correct[64, 24] - correct[64, 12]
    gain128 = correct[128, 24] - correct[128, 12]
    contrasts = {}
    for name, a, b in (("neighbor_gain_K64", correct[64, 24], correct[64, 12]),
                       ("neighbor_gain_K128", correct[128, 24], correct[128, 12]),
                       ("interaction_K128_gain_minus_K64_gain", gain128, gain64)):
        ci = _paired_bootstrap_scene_cluster(a, b, labels, base["sequence"])
        delta = np.mean([(a-b)[labels == c].mean() for c in range(30)]) * 100
        contrasts[name] = dict(delta_macro_pp=delta, scene_ci95_pp=ci["macro_ci95_pp"])
    result = dict(test_instances=len(labels), scenes=len(np.unique(base["sequence"])),
                  macro_accuracy=table, paired_scene_bootstrap_10000=contrasts)
    (args.artifacts / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
