"""Multi-GPU work-stealing launcher & result aggregator for TSG-3D extension runs.

Automatically scales across all visible CUDA devices (e.g. 4x5090 or 4xH100 or 1xGPU),
skips already-completed runs, and consolidates all test metrics & predictions under
`results/ext/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from me2503_gp.config import PROJECT
from me2503_gp.ext.train_ext import ext_run_dir


def _run_key(r: dict) -> str:
    return f"{r['input_mode']}__{r['selector']}__{r['recipe']}__{r['model']}__k{r['budget']}__seed{r['seed']}"


def aggregate(config_path: Path, out_dir: Path) -> None:
    cfg = json.loads(config_path.read_text())
    records = []
    pred_dict = {}
    labels_ref = None

    for r in cfg["experiments"]:
        rdir = ext_run_dir(
            r["model"], r["input_mode"], r["selector"], int(r["budget"]), int(r["seed"]), r["recipe"]
        )
        mpath = rdir / "test_metrics.json"
        ppath = rdir / "test_predictions.npz"
        if not (mpath.exists() and ppath.exists()):
            continue
        rec = json.loads(mpath.read_text())
        rec["group"] = r.get("group", "ext")
        rec["tier"] = r.get("tier", "tier1")
        records.append(rec)
        npz = np.load(ppath)
        if labels_ref is None:
            labels_ref = npz["labels"]
        pred_dict[_run_key(r)] = npz["predictions"]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ext_test_metrics.json").write_text(json.dumps({"records": records}, indent=2) + "\n")
    if labels_ref is not None:
        np.savez_compressed(out_dir / "ext_test_predictions.npz", labels=labels_ref, **pred_dict)

    # Group summary CSV
    groups = defaultdict(list)
    for rec in records:
        gkey = (
            rec.get("group", "ext"),
            rec["input_mode"],
            rec["selector"],
            rec["recipe"],
            rec["model"],
            int(rec["budget"]),
        )
        groups[gkey].append(rec)

    csv_rows = []
    for gkey, recs in sorted(groups.items()):
        recs.sort(key=lambda x: int(x["seed"]))
        ma = np.array([x["macro_accuracy"] * 100.0 for x in recs], dtype=np.float64)
        oa = np.array([x["accuracy"] * 100.0 for x in recs], dtype=np.float64)
        csv_rows.append(
            {
                "group": gkey[0],
                "input_mode": gkey[1],
                "selector": gkey[2],
                "recipe": gkey[3],
                "model": gkey[4],
                "budget": gkey[5],
                "n_seeds": len(recs),
                "parameters": recs[0].get("parameters", 0),
                "macro_mean_pct": round(float(ma.mean()), 4),
                "macro_sd_pct": round(float(ma.std(ddof=1)) if len(ma) > 1 else 0.0, 4),
                "oa_mean_pct": round(float(oa.mean()), 4),
                "oa_sd_pct": round(float(oa.std(ddof=1)) if len(oa) > 1 else 0.0, 4),
                "seeds": ",".join(str(x["seed"]) for x in recs),
            }
        )

    if csv_rows:
        with (out_dir / "ext_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print(json.dumps({"aggregated_runs": len(records), "summary_groups": len(csv_rows), "out_dir": str(out_dir)}))


def main() -> None:
    p = argparse.ArgumentParser(description="Parallel multi-GPU runner for TSG-3D extension panel.")
    p.add_argument("--config", type=Path, default=PROJECT / "configs" / "ext_experiments.json")
    p.add_argument("--tier", choices=["tier1", "tier2", "all"], default="all")
    p.add_argument("--group", default=None)
    p.add_argument("--slice", default=None, help="Optional Python-style slice START:END within the filtered run list")
    p.add_argument("--gpus", type=int, default=None, help="Limit worker count (default: all visible CUDA GPUs)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "ext")
    args = p.parse_args()

    if args.aggregate_only:
        aggregate(args.config, args.out_dir)
        return

    cfg = json.loads(args.config.read_text())
    epochs = int(cfg.get("epochs", 240))
    batch_size = int(cfg.get("batch_size", 128))
    selected = []
    for r in cfg["experiments"]:
        if args.tier != "all" and r.get("tier") != args.tier:
            continue
        if args.group is not None and r.get("group") != args.group:
            continue
        selected.append(r)

    if args.slice:
        s_start, s_end = args.slice.split(":", 1)
        lo = int(s_start) if s_start else None
        hi = int(s_end) if s_end else None
        selected = selected[lo:hi]

    if args.dry_run:
        for r in selected:
            print(_run_key(r))
        print(f"Total selected runs: {len(selected)}")
        return

    n_gpu = torch.cuda.device_count()
    if n_gpu < 1:
        raise RuntimeError("No CUDA devices visible")
    workers = min(n_gpu, args.gpus) if args.gpus else n_gpu

    q: queue.Queue = queue.Queue()
    for r in selected:
        q.put(r)

    errors = []
    err_lock = threading.Lock()

    def worker(gpu_id: int) -> None:
        while True:
            try:
                r = q.get_nowait()
            except queue.Empty:
                return
            r_epochs = int(r.get("epochs", epochs))
            r_bs = int(r.get("batch_size", batch_size))
            cmd = [
                sys.executable, "-m", "me2503_gp.ext.train_ext",
                "--model", r["model"],
                "--input-mode", r["input_mode"],
                "--selector", r["selector"],
                "--budget", str(r["budget"]),
                "--seed", str(r["seed"]),
                "--recipe", r["recipe"],
                "--epochs", str(r_epochs),
                "--batch-size", str(r_bs),
                "--device", f"cuda:{gpu_id}",
            ]
            tag = _run_key(r)
            t0 = time.monotonic()
            print(f"[GPU {gpu_id}] START {tag}", flush=True)
            proc = subprocess.run(cmd, check=False)
            dt = time.monotonic() - t0
            if proc.returncode != 0:
                print(f"[GPU {gpu_id}] FAIL  {tag} rc={proc.returncode} ({dt:.1f}s)", flush=True)
                with err_lock:
                    errors.append((tag, proc.returncode))
            else:
                print(f"[GPU {gpu_id}] DONE  {tag} ({dt:.1f}s)", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    aggregate(args.config, args.out_dir)
    if errors:
        raise SystemExit(f"Some runs failed: {errors}")


if __name__ == "__main__":
    main()
