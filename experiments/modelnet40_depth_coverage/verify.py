"""Recompute both clean-view comparisons from the bundled predictions."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np

SEEDS = (11, 23, 37)
SETTINGS = ("U256", "R256", "P256", "F256", "L256")
EXPERIMENTS = {
    "add_depth": ("R256", "U256"),
    "spread_vs_random": ("F256", "P256"),
    "local_vs_random": ("L256", "P256"),
}
N_RESAMPLES = 10000


def paired_interval(per_object):
    rng = np.random.default_rng(506)
    estimates = []
    for _ in range(0, N_RESAMPLES, 250):
        indices = rng.integers(len(per_object), size=(250, len(per_object)))
        estimates.extend(per_object[indices].mean(axis=1))
    return np.quantile(estimates, [.025, .975]).tolist()


def recompute(bundle):
    with ZipFile(bundle) as files:
        manifest = json.loads(files.read("dataset.json"))
        rows = manifest["splits"]["test"]["rows"]
        targets = np.array([row["label"] for row in rows])
        assert len(rows) == 2468 and len({row["entry"] for row in rows}) == len(rows)
        correct = {}
        for setting in SETTINGS:
            predictions = []
            for seed in SEEDS:
                name = f"predictions/{setting}_seed{seed}.npz"
                with np.load(BytesIO(files.read(name)), allow_pickle=False) as record:
                    predictions.append(record["test"][0])
            predictions = np.stack(predictions)
            assert predictions.shape == (len(SEEDS), len(rows))
            assert predictions.min() >= 0 and predictions.max() < len(manifest["classes"])
            correct[setting] = predictions == targets
        audit = json.loads(files.read("sampling_audit.json"))
    comparisons = {}
    for label, (candidate, reference) in EXPERIMENTS.items():
        diff = (correct[candidate].astype(np.float32) - correct[reference]).mean(axis=0)
        comparisons[label] = {
            "candidate": candidate, "reference": reference,
            "delta_pp": float(diff.mean() * 100),
            "ci95_pp": [value * 100 for value in paired_interval(diff)],
        }
    return {
        "test_objects": len(rows), "seeds": list(SEEDS), "bootstrap_draws": N_RESAMPLES,
        "accuracy_pct": {key: float(values.mean() * 100) for key, values in correct.items()},
        "comparisons": comparisons,
        "median_normalized_coverage_error": dict(zip(
            audit["strategies"], np.median(audit["test"], axis=0).tolist(), strict=True)),
    }


def check_close(measured, recorded):
    if isinstance(recorded, dict):
        assert measured.keys() == recorded.keys()
        for key in recorded:
            check_close(measured[key], recorded[key])
    elif isinstance(recorded, list):
        for value, expected in zip(measured, recorded, strict=True):
            check_close(value, expected)
    elif isinstance(recorded, (int, float)):
        np.testing.assert_allclose(measured, recorded, atol=1e-5, rtol=0)
    else:
        assert measured == recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--bundle", type=Path, default=here / "reproducibility.zip")
    parser.add_argument("--expected", type=Path, default=here / "results.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = recompute(args.bundle)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    else:
        check_close(result, json.loads(args.expected.read_text()))
        print(f"Verified {len(SETTINGS) * len(SEEDS)} prediction files on {result['test_objects']:,} test objects.")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
