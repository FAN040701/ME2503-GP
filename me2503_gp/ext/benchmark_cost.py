"""Ext-4: End-to-end system cost benchmark (L_total = L_repr + L_cls + storage).

Measures synchronized CUDA forward latencies (median & p95 at batch=1 and batch=64),
fine-grained PCA normal vs EdgeConv decomposition inside `tri_ppf_local`, CPU/GPU
selector construction latencies (Random, Raw-FPS, GPU-FPS, SOR+FPS, CC+FPS, 2D-FPS),
and per-instance transmission/storage footprint in bytes.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from me2503_gp.config import BASE, PROJECT
from me2503_gp.ext.selectors import (
    build_projection_u,
    extract_uv_rays,
    fps_2d_order,
    random_order,
    raw_fps_order,
    sor_fps_order,
)
from me2503_gp.ext.train_ext import build_ext_model
from me2503_gp.geometry import center_input, neighbor_indices, triangle_features
from me2503_gp.geometry_extra import normal_features
from me2503_gp.models import fps as gpu_fps
from me2503_gp.select import select_one


def _stats_ms(times_s: list[float]) -> dict:
    arr = np.asarray(times_s, dtype=np.float64) * 1000.0
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "n": int(len(arr)),
    }


def benchmark_selectors(n_samples: int = 120, budget: int = 64, device: torch.device = torch.device("cuda:0")) -> dict:
    """Measure per-instance L_repr construction latency on real T-LESS test observations."""
    folder = BASE / "processed" / "test"
    xyz = np.load(folder / "xyz.npy", mmap_mode="r")
    counts = np.load(folder / "counts.npy")
    meta = json.loads((folder / "instances.json").read_text())

    # Pick representative test instances across scenes
    step = max(1, len(counts) // n_samples)
    idxs = list(range(0, len(counts), step))[:n_samples]
    clouds = [np.array(xyz[i, : int(counts[i])], copy=True) for i in idxs]
    centroids = [np.asarray(meta[i]["centroid_mm"], dtype=np.float32) for i in idxs]
    uvs = [extract_uv_rays(p, c) for p, c in zip(clouds, centroids)]

    # Warm up Numba JIT & CUDA
    _ = raw_fps_order(clouds[0], budget)
    _ = fps_2d_order(uvs[0], budget)
    _ = select_one(clouds[0])
    if device.type == "cuda":
        t_warm = torch.as_tensor(clouds[0][None], device=device)
        for _ in range(10):
            _ = gpu_fps(t_warm, budget)
        torch.cuda.synchronize(device)

    results = {}

    # 1. Random selection
    ts = []
    for k_i, p in enumerate(clouds):
        t0 = time.perf_counter()
        sel = random_order(len(p), budget, f"bench/{k_i}")
        _ = p[sel] - p[sel].mean(0, keepdims=True)
        ts.append(time.perf_counter() - t0)
    results["random_cpu"] = _stats_ms(ts)

    # 2. 2D-FPS + U_b normalization (zero depth)
    ts = []
    for uv in uvs:
        t0 = time.perf_counter()
        sel = fps_2d_order(uv, budget)
        _ = build_projection_u(uv[sel], mode="norm")
        ts.append(time.perf_counter() - t0)
    results["uv_2dfps_cpu"] = _stats_ms(ts)

    # 3. Raw 3D-FPS (CPU Numba)
    ts = []
    for p in clouds:
        t0 = time.perf_counter()
        sel = raw_fps_order(p, budget)
        _ = p[sel]
        ts.append(time.perf_counter() - t0)
    results["raw_fps_cpu"] = _stats_ms(ts)

    # 4. Raw 3D-FPS (GPU PyTorch, batch=1)
    if device.type == "cuda":
        ts = []
        for p in clouds:
            pt = torch.as_tensor(p[None], device=device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            sel = gpu_fps(pt, budget)
            _ = pt[0, sel[0]]
            torch.cuda.synchronize(device)
            ts.append(time.perf_counter() - t0)
        results["raw_fps_gpu"] = _stats_ms(ts)

    # 5. SOR + 3D-FPS (CPU)
    ts = []
    for p in clouds:
        t0 = time.perf_counter()
        sel = sor_fps_order(p, budget)
        _ = p[sel]
        ts.append(time.perf_counter() - t0)
    results["sor_fps_cpu"] = _stats_ms(ts)

    # 6. Full SOR + CC + 3D-FPS (`select_one`, selects 512 prefix, same as ME2503-GP)
    ts = []
    for p in clouds:
        t0 = time.perf_counter()
        sel512, _, _ = select_one(p)
        _ = p[sel512[:budget]]
        ts.append(time.perf_counter() - t0)
    results["cc_fps_512_cpu"] = _stats_ms(ts)

    return results


@torch.no_grad()
def benchmark_models(
    device: torch.device,
    warmup: int = 30,
    iters: int = 200,
) -> tuple[list[dict], dict]:
    """Measure synchronized GPU classifier forward latency across models & budgets."""
    specs = [
        ("pointnet_full", 64),
        ("pointnet2_knn", 64),
        ("xyz_local", 16),
        ("xyz_local", 32),
        ("xyz_local", 64),
        ("xyz_local", 128),
        ("xyz_local", 512),
        ("tri_local", 64),
        ("ppf_local", 64),
        ("tri_ppf_local", 16),
        ("tri_ppf_local", 32),
        ("tri_ppf_local", 64),
        ("tri_ppf_local", 128),
        ("tri_ppf_local", 512),
        ("dgcnn_xyz", 64),
        ("dgcnn_xyz", 128),
        ("dgcnn_xyz", 512),
        ("dgcnn_tri_ppf", 64),
        ("dgcnn_tri_ppf", 128),
    ]

    rows = []
    for model_name, budget in specs:
        model = build_ext_model(model_name).to(device).eval()
        n_params = int(sum(p.numel() for p in model.parameters()))
        row = {
            "model": model_name,
            "budget": budget,
            "parameters": n_params,
            "param_mb_fp32": round(n_params * 4 / (1024 * 1024), 3),
            "input_bytes_fp32": budget * 3 * 4,
            "input_bytes_fp16": budget * 3 * 2,
        }
        for bs in (1, 64):
            x = torch.randn(bs, budget, 3, device=device, dtype=torch.float32)
            for _ in range(warmup):
                _ = model(x, None)
            torch.cuda.synchronize(device)
            ts = []
            for _ in range(iters):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _ = model(x, None)
                torch.cuda.synchronize(device)
                ts.append(time.perf_counter() - t0)
            st = _stats_ms(ts)
            row[f"b{bs}_median_ms"] = st["median_ms"]
            row[f"b{bs}_p95_ms"] = st["p95_ms"]
            row[f"b{bs}_per_inst_ms"] = round(st["median_ms"] / bs, 4)
        rows.append(row)
        del model
        torch.cuda.empty_cache()

    # Fine-grained internal breakdown of tri_ppf_local at K=64 and K=128 (batch=1 & 64)
    breakdown = {}
    model = build_ext_model("tri_ppf_local").to(device).eval()
    for budget in (32, 64, 128, 512):
        breakdown[f"k{budget}"] = {}
        for bs in (1, 64):
            x = torch.randn(bs, budget, 3, device=device, dtype=torch.float32)
            for _ in range(warmup):
                xc = center_input(x, None)
                idx = neighbor_indices(xc, None, False)
                _ = triangle_features(xc.float(), idx)
                _ = normal_features(xc.float(), idx, None, False, 12, False)
                _ = model(x, None)
            torch.cuda.synchronize(device)

            t_knn, t_tri, t_norm, t_total = [], [], [], []
            for _ in range(iters):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                xc = center_input(x, None)
                idx = neighbor_indices(xc, None, False)
                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                _ = triangle_features(xc.float(), idx)
                torch.cuda.synchronize(device)
                t2 = time.perf_counter()
                _ = normal_features(xc.float(), idx, None, False, 12, False)
                torch.cuda.synchronize(device)
                t3 = time.perf_counter()
                _ = model(x, None)
                torch.cuda.synchronize(device)
                t4 = time.perf_counter()
                t_knn.append(t1 - t0)
                t_tri.append(t2 - t1)
                t_norm.append(t3 - t2)
                t_total.append(t4 - t3)

            med_tot = _stats_ms(t_total)["median_ms"]
            med_knn = _stats_ms(t_knn)["median_ms"]
            med_tri = _stats_ms(t_tri)["median_ms"]
            med_norm = _stats_ms(t_norm)["median_ms"]
            breakdown[f"k{budget}"][f"batch{bs}"] = {
                "total_cls_median_ms": med_tot,
                "knn_graph_median_ms": med_knn,
                "triangle_feat_median_ms": med_tri,
                "pca_normals_eigh_median_ms": med_norm,
                "edgeconv_backbone_est_ms": round(max(0.0, med_tot - med_knn - med_tri - med_norm), 4),
            }
    return rows, breakdown


def storage_table() -> list[dict]:
    """Exact per-instance storage / transmission footprint across representations."""
    entries = [
        ("Raw depth crop (64x64 uint16 + mask)", 64 * 64 * 2 + 64 * 64 // 8),
        ("Dense visible XYZ (2048 pts, fp32)", 2048 * 3 * 4),
        ("Dense visible XYZ (512 pts, fp32)", 512 * 3 * 4),
        ("Sparse XYZ (128 pts, fp32)", 128 * 3 * 4),
        ("Sparse XYZ (64 pts, fp32)", 64 * 3 * 4),
        ("Sparse XYZ (64 pts, fp16)", 64 * 3 * 2),
        ("Sparse XYZ (32 pts, fp32)", 32 * 3 * 4),
        ("Sparse XYZ (16 pts, fp32)", 16 * 3 * 4),
        ("Projection-only U_64 (2D, fp32)", 64 * 2 * 4),
        ("Projection-only U_64 (2D, fp16)", 64 * 2 * 2),
    ]
    ref_bytes = 2048 * 3 * 4
    return [
        {
            "representation": name,
            "bytes": b,
            "kb": round(b / 1024.0, 3),
            "compression_vs_2048xyz": round(ref_bytes / b, 2),
        }
        for name, b in entries
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Ext-4 end-to-end latency and storage benchmark.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--selector-samples", type=int, default=120)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--skip-selectors", action="store_true")
    p.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "ext")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)

    sel_res = {} if args.skip_selectors else benchmark_selectors(args.selector_samples, 64, device)
    model_rows, breakdown = benchmark_models(device, warmup=30, iters=args.iters)
    stor = storage_table()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "selectors_k64_l_repr": sel_res,
        "models_l_cls": model_rows,
        "tri_ppf_internal_breakdown": breakdown,
        "storage_footprint": stor,
    }
    (args.out_dir / "ext4_cost_benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (args.out_dir / "ext4_cost_models.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(model_rows[0].keys()))
        w.writeheader()
        w.writerows(model_rows)

    print(json.dumps({"status": "ok", "gpu": payload["gpu"], "selectors": sel_res, "k64_breakdown": breakdown["k64"]}, indent=2))


if __name__ == "__main__":
    main()
