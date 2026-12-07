"""Ext-0: Paired Bootstrap CIs (instance & 20-scene clustered), confusion matrices,
per-class geometric gain analysis, and optional visibility-stratified audit.

Reads bundled `results/test_predictions.npz` and `results/test_metrics.json`
(and optionally merges extra prediction `.npz` files from `results/ext/`).
Runs on CPU with NumPy/SciPy only; leaves all baseline files untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from me2503_gp.config import BASE, PROJECT


def _key(r: dict) -> str:
    if "input_mode" in r and "selector" in r:
        return f"{r['input_mode']}__{r['selector']}__{r['recipe']}__{r['model']}__k{r['budget']}__seed{r['seed']}"
    return f"{r['recipe']}__{r['model']}__{r['method']}__k{r['budget']}__seed{r['seed']}"


def _macro_acc_from_correct(correct: np.ndarray, labels: np.ndarray, n_classes: int = 30) -> float:
    vals = []
    for c in range(n_classes):
        m = labels == c
        if m.any():
            vals.append(float(correct[m].mean()))
    return float(np.mean(vals))


def _paired_bootstrap_instance(
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261207,
    n_classes: int = 30,
) -> dict:
    """Stratified per-class paired bootstrap for both macro and overall accuracy."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    diff = corr_a - corr_b  # (N,) average over seeds or single seed

    # Point estimates
    oa_a, oa_b = float(corr_a.mean()), float(corr_b.mean())
    ma_a = _macro_acc_from_correct(corr_a, labels, n_classes)
    ma_b = _macro_acc_from_correct(corr_b, labels, n_classes)

    # Pre-split indices per class for exact fast stratified macro bootstrap
    cls_diffs = [diff[labels == c] for c in range(n_classes)]
    cls_counts = np.array([len(d) for d in cls_diffs], dtype=np.float64)
    cls_weights = cls_counts / cls_counts.sum()

    macro_samples = np.zeros(n_boot, dtype=np.float64)
    oa_samples = np.zeros(n_boot, dtype=np.float64)

    # Chunked to keep memory low
    chunk = 1000
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        cls_means = np.empty((n_classes, b), dtype=np.float64)
        for c, d_c in enumerate(cls_diffs):
            idx = rng.integers(0, len(d_c), size=(b, len(d_c)))
            cls_means[c] = d_c[idx].mean(axis=1)
        macro_samples[start : start + b] = cls_means.mean(axis=0)
        oa_samples[start : start + b] = cls_weights @ cls_means

    return {
        "delta_macro_pp": (ma_a - ma_b) * 100.0,
        "macro_ci95_pp": [
            float(np.percentile(macro_samples, 2.5) * 100.0),
            float(np.percentile(macro_samples, 97.5) * 100.0),
        ],
        "delta_oa_pp": (oa_a - oa_b) * 100.0,
        "oa_ci95_pp": [
            float(np.percentile(oa_samples, 2.5) * 100.0),
            float(np.percentile(oa_samples, 97.5) * 100.0),
        ],
        "macro_a_pct": ma_a * 100.0,
        "macro_b_pct": ma_b * 100.0,
        "oa_a_pct": oa_a * 100.0,
        "oa_b_pct": oa_b * 100.0,
        "n_instances": int(n),
        "n_boot": int(n_boot),
    }


def _paired_bootstrap_scene_cluster(
    corr_a: np.ndarray,
    corr_b: np.ndarray,
    labels: np.ndarray,
    sequences: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261208,
    n_classes: int = 30,
) -> dict:
    """Cluster paired bootstrap over the 20 independent BOP test scenes."""
    rng = np.random.default_rng(seed)
    unique_scenes = np.unique(sequences)
    n_scenes = len(unique_scenes)

    # Precompute per-scene per-class counts and sums of corr_a, corr_b
    scene_counts = np.zeros((n_scenes, n_classes), dtype=np.float64)
    scene_sum_a = np.zeros((n_scenes, n_classes), dtype=np.float64)
    scene_sum_b = np.zeros((n_scenes, n_classes), dtype=np.float64)

    for si, seq in enumerate(unique_scenes):
        m = sequences == seq
        lbl = labels[m]
        ca = corr_a[m]
        cb = corr_b[m]
        for c in range(n_classes):
            mc = lbl == c
            if mc.any():
                scene_counts[si, c] = mc.sum()
                scene_sum_a[si, c] = ca[mc].sum()
                scene_sum_b[si, c] = cb[mc].sum()

    macro_diffs = np.empty(n_boot, dtype=np.float64)
    oa_diffs = np.empty(n_boot, dtype=np.float64)

    idx_all = rng.integers(0, n_scenes, size=(n_boot, n_scenes))
    # Draw scene multiplicity weights (n_boot, n_scenes)
    weights = np.zeros((n_boot, n_scenes), dtype=np.float64)
    for b_i in range(n_boot):
        weights[b_i] = np.bincount(idx_all[b_i], minlength=n_scenes)

    tot_cnt = weights @ scene_counts  # (n_boot, n_classes)
    tot_a = weights @ scene_sum_a
    tot_b = weights @ scene_sum_b

    valid = tot_cnt > 0
    # Compute macro accuracy over classes present in each scene resample
    acc_a = np.divide(tot_a, tot_cnt, out=np.zeros_like(tot_a), where=valid)
    acc_b = np.divide(tot_b, tot_cnt, out=np.zeros_like(tot_b), where=valid)
    n_present = valid.sum(axis=1).clip(min=1)
    macro_diffs = ((acc_a - acc_b) * valid).sum(axis=1) / n_present

    oa_tot = tot_cnt.sum(axis=1).clip(min=1)
    oa_diffs = (tot_a.sum(axis=1) - tot_b.sum(axis=1)) / oa_tot

    return {
        "n_scenes": int(n_scenes),
        "n_boot": int(n_boot),
        "macro_ci95_pp": [
            float(np.percentile(macro_diffs, 2.5) * 100.0),
            float(np.percentile(macro_diffs, 97.5) * 100.0),
        ],
        "oa_ci95_pp": [
            float(np.percentile(oa_diffs, 2.5) * 100.0),
            float(np.percentile(oa_diffs, 97.5) * 100.0),
        ],
    }


def _confusion_matrix(preds_list: List[np.ndarray], labels: np.ndarray, n_classes: int = 30) -> np.ndarray:
    """Average confusion matrix (counts) across seeds."""
    cm = np.zeros((n_classes, n_classes), dtype=np.float64)
    for pred in preds_list:
        for t, p in zip(labels, pred):
            cm[int(t), int(p)] += 1.0
    return cm / len(preds_list)


def _top_confusion_pairs(cm: np.ndarray, top_k: int = 20) -> List[dict]:
    """Return top off-diagonal ordered and symmetric confusion pairs."""
    n = cm.shape[0]
    row_sums = cm.sum(axis=1).clip(min=1.0)
    ordered = []
    for i in range(n):
        for j in range(n):
            if i == j or cm[i, j] <= 0:
                continue
            ordered.append(
                {
                    "true_obj_id": i + 1,
                    "pred_obj_id": j + 1,
                    "avg_errors": round(float(cm[i, j]), 2),
                    "error_rate_of_true_pct": round(float(cm[i, j] / row_sums[i] * 100.0), 2),
                    "symmetric_errors": round(float(cm[i, j] + cm[j, i]), 2),
                }
            )
    ordered.sort(key=lambda x: x["avg_errors"], reverse=True)
    return ordered[:top_k]


def _group_correct_vectors(
    rows: List[dict], arrays: Dict[str, np.ndarray], labels: np.ndarray
) -> Tuple[Dict[Tuple[str, str, str, str, int], np.ndarray], Dict[Tuple[str, str, str, str, int], List[np.ndarray]]]:
    grouped_preds: Dict[Tuple[str, str, str, str, int], List[np.ndarray]] = defaultdict(list)
    for r in rows:
        k = _key(r)
        if k not in arrays:
            continue
        imode = r.get("input_mode", "metric_xyz")
        sel = r.get("selector", r.get("method", "cc_fps"))
        gkey = (r["model"], imode, r["recipe"], sel, int(r["budget"]))
        grouped_preds[gkey].append(arrays[k])

    grouped_corr = {}
    for gkey, plist in grouped_preds.items():
        corr = np.mean([(p == labels).astype(np.float64) for p in plist], axis=0)
        grouped_corr[gkey] = corr
    return grouped_corr, grouped_preds


def _visibility_stratified(
    grouped_corr: Dict[Tuple[str, str, str, str, int], np.ndarray],
    labels: np.ndarray,
    instances_json: Path,
) -> Optional[dict]:
    if not instances_json.is_file():
        return None
    meta = json.loads(instances_json.read_text())
    if len(meta) != len(labels):
        return None
    vis = np.array([float(m["visibility"]) for m in meta], dtype=np.float64)
    bins = [
        ("lt_0.50", (vis < 0.50)),
        ("0.50_0.75", (vis >= 0.50) & (vis < 0.75)),
        ("0.75_0.90", (vis >= 0.75) & (vis < 0.90)),
        ("ge_0.90", (vis >= 0.90)),
    ]
    out = {"bin_counts": {name: int(mask.sum()) for name, mask in bins}, "models": {}}
    for gkey, corr in sorted(grouped_corr.items()):
        tag = f"{gkey[0]}__{gkey[1]}__{gkey[2]}__{gkey[3]}__k{gkey[4]}"
        out["models"][tag] = {}
        for name, mask in bins:
            if mask.sum() == 0:
                continue
            out["models"][tag][name] = {
                "oa_pct": round(float(corr[mask].mean() * 100.0), 2),
                "macro_pct": round(float(_macro_acc_from_correct(corr[mask], labels[mask]) * 100.0), 2),
                "n": int(mask.sum()),
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Ext-0 statistical audit on ME2503-GP predictions.")
    p.add_argument("--extra-metrics", type=Path, nargs="*", default=[], help="Optional extra metrics JSONs")
    p.add_argument("--extra-preds", type=Path, nargs="*", default=[], help="Optional extra predictions NPZs")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--eps", type=float, default=2.0, help="Sufficiency tolerance epsilon in pp")
    p.add_argument("--output-dir", type=Path, default=PROJECT / "results" / "ext")
    args = p.parse_args()

    root = PROJECT / "results"
    rows = list(json.loads((root / "test_metrics.json").read_text())["records"])
    base_npz = np.load(root / "test_predictions.npz")
    labels = base_npz["labels"]
    sequences = base_npz["sequence"]
    arrays: Dict[str, np.ndarray] = {k: base_npz[k] for k in base_npz.files}

    for mp in args.extra_metrics:
        if mp.is_file():
            rows.extend(json.loads(mp.read_text())["records"])
    for pp in args.extra_preds:
        if pp.is_file():
            extra = np.load(pp)
            for k in extra.files:
                if k not in ("labels", "sequence", "image_id", "instance"):
                    arrays[k] = extra[k]

    grouped_corr, grouped_preds = _group_correct_vectors(rows, arrays, labels)

    # Core paired comparisons on existing 69 runs
    comparisons = [
        (
            "tri_ppf_64_vs_dgcnn_xyz_128_noise",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("dgcnn_xyz", "metric_xyz", "noise", "cc_fps", 128),
        ),
        (
            "tri_ppf_64_vs_xyz_local_64",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("xyz_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "dgcnn_tri_ppf_64_vs_dgcnn_xyz_64",
            ("dgcnn_tri_ppf", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("dgcnn_xyz", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "dgcnn_tri_ppf_64_vs_tri_ppf_64",
            ("dgcnn_tri_ppf", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "tri_ppf_32_vs_xyz_local_128",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 32),
            ("xyz_local", "metric_xyz", "cell_noise", "cc_fps", 128),
        ),
        (
            "tri_ppf_64_vs_tri_ppf_128",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 128),
        ),
        (
            "tri_ppf_64_cell_vs_noise",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("tri_ppf_local", "metric_xyz", "noise", "cc_fps", 64),
        ),
        (
            "tri_ppf_64_vs_ppf_local_64",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "tri_ppf_64_vs_tri_local_64",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("tri_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "tri_ppf_64_vs_pointnet2_64",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("pointnet2_knn", "metric_xyz", "noise", "cc_fps", 64),
        ),
        (
            "tri_ppf_64_vs_pointnet_64",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("pointnet_full", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        # Four-level geometric information ladder (auto-activated when ext runs exist)
        (
            "ladder_P64_2dfps_vs_Unorm64",
            ("xyz_local", "metric_xyz", "noise", "uv_2dfps", 64),
            ("xyz_local", "u_norm", "u_rot2d_noise", "uv_2dfps", 64),
        ),
        (
            "ladder_P64_metric_vs_Phat64_scalefree_xyz",
            ("xyz_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("xyz_local", "scale_free_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "ladder_P64_metric_vs_Phat64_scalefree_trippf",
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
            ("tri_ppf_local", "scale_free_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "ladder_Uang64_vs_Unorm64",
            ("xyz_local", "u_ang", "u_rot2d_noise", "uv_2dfps", 64),
            ("xyz_local", "u_norm", "u_rot2d_noise", "uv_2dfps", 64),
        ),
        # K=128 dip mechanistic diagnosis
        (
            "k128_large_local_vs_tri_ppf_128",
            ("tri_ppf_large_local", "metric_xyz", "cell_noise", "cc_fps", 128),
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 128),
        ),
        (
            "k128_large_local_vs_tri_ppf_64",
            ("tri_ppf_large_local", "metric_xyz", "cell_noise", "cc_fps", 128),
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        (
            "k128_cell_noise_full_vs_tri_ppf_128",
            ("tri_ppf_local", "metric_xyz", "cell_noise_full", "cc_fps", 128),
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 128),
        ),
        (
            "k128_cell_noise_full_vs_tri_ppf_64",
            ("tri_ppf_local", "metric_xyz", "cell_noise_full", "cc_fps", 128),
            ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        ),
        # Selector preprocessing ablation (matched `noise` recipe, K=64)
        (
            "sel_raw_fps_vs_random_xyz64",
            ("xyz_local", "metric_xyz", "noise", "raw_fps", 64),
            ("xyz_local", "metric_xyz", "noise", "random", 64),
        ),
        (
            "sel_sor_fps_vs_raw_fps_xyz64",
            ("xyz_local", "metric_xyz", "noise", "sor_fps", 64),
            ("xyz_local", "metric_xyz", "noise", "raw_fps", 64),
        ),
        (
            "sel_cc_fps_vs_sor_fps_xyz64",
            ("xyz_local", "metric_xyz", "noise", "cc_fps", 64),
            ("xyz_local", "metric_xyz", "noise", "sor_fps", 64),
        ),
        (
            "sel_raw_fps_vs_random_trippf64",
            ("tri_ppf_local", "metric_xyz", "noise", "raw_fps", 64),
            ("tri_ppf_local", "metric_xyz", "noise", "random", 64),
        ),
        (
            "sel_sor_fps_vs_raw_fps_trippf64",
            ("tri_ppf_local", "metric_xyz", "noise", "sor_fps", 64),
            ("tri_ppf_local", "metric_xyz", "noise", "raw_fps", 64),
        ),
        (
            "sel_cc_fps_vs_sor_fps_trippf64",
            ("tri_ppf_local", "metric_xyz", "noise", "cc_fps", 64),
            ("tri_ppf_local", "metric_xyz", "noise", "sor_fps", 64),
        ),
    ]

    # Auto-add sufficiency checks against dense visible references P_512 and P_all (2048)
    for ref_model, ref_sel, ref_budget in [
        ("tri_ppf_local", "cc_fps", 512),
        ("tri_ppf_local", "all_valid", 2048),
        ("dgcnn_xyz", "cc_fps", 512),
        ("xyz_local", "cc_fps", 512),
        ("xyz_local", "all_valid", 2048),
    ]:
        rkey = (ref_model, "metric_xyz", "noise", ref_sel, ref_budget)
        if rkey in grouped_corr:
            for cand_key in sorted(grouped_corr.keys()):
                if cand_key == rkey:
                    continue
                cname = f"{cand_key[0]}_{cand_key[1]}_{cand_key[2]}_{cand_key[3]}_k{cand_key[4]}__vs__{ref_model}_{ref_sel}_k{ref_budget}"
                comparisons.append((cname, cand_key, rkey))

    paired_results = {}
    for name, ka, kb in comparisons:
        if ka not in grouped_corr or kb not in grouped_corr:
            continue
        inst = _paired_bootstrap_instance(grouped_corr[ka], grouped_corr[kb], labels, n_boot=args.n_boot)
        scene = _paired_bootstrap_scene_cluster(
            grouped_corr[ka], grouped_corr[kb], labels, sequences, n_boot=args.n_boot
        )
        paired_results[name] = {
            "a": list(ka),
            "b": list(kb),
            "instance_bootstrap": inst,
            "scene_cluster_bootstrap": scene,
            "sufficient_eps_instance": bool(inst["macro_ci95_pp"][0] >= -args.eps),
            "sufficient_eps_scene": bool(scene["macro_ci95_pp"][0] >= -args.eps),
        }

    # Confusion matrices for flagship models
    cm_targets = {
        "tri_ppf_local_k64": ("tri_ppf_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        "dgcnn_tri_ppf_k64": ("dgcnn_tri_ppf", "metric_xyz", "cell_noise", "cc_fps", 64),
        "xyz_local_k64": ("xyz_local", "metric_xyz", "cell_noise", "cc_fps", 64),
        "dgcnn_xyz_k128": ("dgcnn_xyz", "metric_xyz", "noise", "cc_fps", 128),
        "pointnet_full_k64": ("pointnet_full", "metric_xyz", "cell_noise", "cc_fps", 64),
    }
    confusions = {}
    for cname, gkey in cm_targets.items():
        if gkey in grouped_preds:
            cm = _confusion_matrix(grouped_preds[gkey], labels)
            confusions[cname] = {
                "top_pairs": _top_confusion_pairs(cm, top_k=20),
                "matrix": np.round(cm, 3).tolist(),
            }

    # Per-class summary table
    per_class_rows = []
    for c in range(30):
        m = labels == c
        row = {"obj_id": c + 1, "test_support": int(m.sum())}
        for cname, gkey in cm_targets.items():
            if gkey in grouped_corr:
                row[f"{cname}_pct"] = round(float(grouped_corr[gkey][m].mean() * 100.0), 2)
        if "tri_ppf_local_k64_pct" in row and "xyz_local_k64_pct" in row:
            row["geom_gain_pp"] = round(row["tri_ppf_local_k64_pct"] - row["xyz_local_k64_pct"], 2)
        per_class_rows.append(row)

    # Optional visibility stratification (requires processed/test/instances.json)
    vis_audit = _visibility_stratified(grouped_corr, labels, BASE / "processed" / "test" / "instances.json")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "eps_pp": args.eps,
        "n_boot": args.n_boot,
        "n_test_instances": int(len(labels)),
        "n_test_scenes": int(len(np.unique(sequences))),
        "paired_bootstrap": paired_results,
        "confusions": {k: {"top_pairs": v["top_pairs"]} for k, v in confusions.items()},
        "per_class": per_class_rows,
        "visibility_stratified": vis_audit,
    }
    (args.output_dir / "ext0_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "ext0_confusion_matrices.json").write_text(json.dumps(confusions) + "\n")

    # Write CSV tables for easy inspection and LaTeX rendering
    with (args.output_dir / "ext0_per_class.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    if "tri_ppf_local_k64" in confusions:
        top_p = confusions["tri_ppf_local_k64"]["top_pairs"]
        with (args.output_dir / "ext0_confusion_pairs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(top_p[0].keys()))
            w.writeheader()
            w.writerows(top_p)

    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(args.output_dir),
                "paired_comparisons": len(paired_results),
                "visibility_stratified": vis_audit is not None,
                "headline": {
                    k: {
                        "delta_macro_pp": round(v["instance_bootstrap"]["delta_macro_pp"], 2),
                        "inst_ci95": [round(x, 2) for x in v["instance_bootstrap"]["macro_ci95_pp"]],
                        "scene_ci95": [round(x, 2) for x in v["scene_cluster_bootstrap"]["macro_ci95_pp"]],
                    }
                    for k, v in list(paired_results.items())[:8]
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
