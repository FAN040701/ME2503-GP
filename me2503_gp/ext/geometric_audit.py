"""Ext-6: Geometric Compatibility Audit & Submodular Evidence Selection (CGES).

Two complementary tracks reported strictly separately:
  Track A (Real Industrial Parts — T-LESS 30 CAD Models):
    Computes exact millimeter point-to-CAD-surface distances on real PrimeSense
    test instances against all 30 T-LESS industrial parts at tau in {3, 5, 8, 12} mm.
    Audits Random / 2D-FPS / 3D-FPS / Gradient-Saliency / CGES-Oracle / CGES-LabelFree,
    quantifies the "Classification Correct yet Geometrically Ambiguous" paradox rate,
    correlates the 30x30 geometric ambiguity matrix with the neural confusion matrix,
    and feeds CGES-selected points into `tri_ppf_local` to test classification vs disambiguation.

  Track B (Controlled Parametric Furniture Library — Chair/Stool/Wall Shelf/Table/Desk):
    Exact analytical box-union surface distances with strict train/test variant split,
    verifying the 2-point minimal sufficient pair (Geometry Detective) and theoretical
    unidentifiable partial-observation boundary.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from me2503_gp.config import BASE, PROJECT
from me2503_gp.ext.cges import greedy_cges_batch_gpu, greedy_cges_single
from me2503_gp.ext.train_ext import build_ext_model
from me2503_gp.metrics import metrics


# ---------------------------------------------------------------------------
# Track B: Controlled Parametric Box-Union Furniture Library (Exact Distances)
# ---------------------------------------------------------------------------

def _box_surface_distance(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from points `(N, 3)` to axis-aligned box surface `[lo, hi]`."""
    # Outside distance
    outside = np.maximum(np.maximum(lo - pts, 0.0), pts - hi)
    d_out = np.linalg.norm(outside, axis=-1)
    # Inside distance to nearest face
    inside_mask = np.all((pts >= lo) & (pts <= hi), axis=-1)
    d_in = np.minimum(pts - lo, hi - pts).min(axis=-1)
    return np.where(inside_mask, d_in, d_out)


def _union_surface_distance(pts: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    dists = np.stack([_box_surface_distance(pts, lo, hi) for lo, hi in boxes], axis=0)
    return dists.min(axis=0)


def _sample_box_union(boxes: list[tuple[np.ndarray, np.ndarray]], n_pts: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly sample `n_pts` points on the outer faces of a list of axis-aligned boxes."""
    face_areas = []
    face_specs = []
    for lo, hi in boxes:
        dx, dy, dz = hi - lo
        # 6 faces: (fixed_axis, fixed_val, u_axis, v_axis)
        specs = [
            (0, lo[0], 1, 2, dy * dz),
            (0, hi[0], 1, 2, dy * dz),
            (1, lo[1], 0, 2, dx * dz),
            (1, hi[1], 0, 2, dx * dz),
            (2, lo[2], 0, 1, dx * dy),
            (2, hi[2], 0, 1, dx * dy),
        ]
        for s in specs:
            if s[4] > 1e-8:
                face_areas.append(s[4])
                face_specs.append((lo, hi, s[0], s[1], s[2], s[3]))
    probs = np.asarray(face_areas, dtype=np.float64)
    probs /= probs.sum()
    chosen = rng.choice(len(face_specs), size=n_pts, p=probs)
    out = np.empty((n_pts, 3), dtype=np.float32)
    for idx, fi in enumerate(chosen):
        lo, hi, fa, fv, ua, va = face_specs[fi]
        out[idx, fa] = fv
        out[idx, ua] = rng.uniform(lo[ua], hi[ua])
        out[idx, va] = rng.uniform(lo[va], hi[va])
    return out


def _make_furniture_shape(cls_name: str, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate parametric furniture shape sharing a canonical horizontal top/seat plate."""
    # Shared seat/surface plate around z in [0.45, 0.50] for chair/stool/wall_shelf,
    # and taller top around z in [0.70, 0.75] for table/desk
    if cls_name in ("chair", "stool", "wall_shelf"):
        w = float(rng.uniform(0.42, 0.50))
        d = float(rng.uniform(0.42, 0.50))
        h = float(rng.uniform(0.44, 0.48))
        t = 0.04
        seat = (np.array([-w / 2, -d / 2, h]), np.array([w / 2, d / 2, h + t]))
        boxes = [seat]
        if cls_name in ("chair", "stool"):
            lw = 0.04
            for sx in (-1, 1):
                for sy in (-1, 1):
                    cx = sx * (w / 2 - lw / 2)
                    cy = sy * (d / 2 - lw / 2)
                    boxes.append((np.array([cx - lw / 2, cy - lw / 2, 0.0]), np.array([cx + lw / 2, cy + lw / 2, h])))
        if cls_name == "chair":
            bh = float(rng.uniform(0.40, 0.50))
            boxes.append((np.array([-w / 2, -d / 2, h + t]), np.array([w / 2, -d / 2 + 0.04, h + t + bh])))
        if cls_name == "wall_shelf":
            # Wall-mounted shelf with upper backsplash plate matching chair backrest, no legs
            bh = float(rng.uniform(0.40, 0.50))
            boxes.append((np.array([-w / 2, -d / 2, h + t]), np.array([w / 2, -d / 2 + 0.04, h + t + bh])))
        return boxes

    if cls_name in ("table", "desk"):
        w = float(rng.uniform(0.95, 1.15))
        d = float(rng.uniform(0.55, 0.65))
        h = float(rng.uniform(0.70, 0.74))
        t = 0.04
        top = (np.array([-w / 2, -d / 2, h]), np.array([w / 2, d / 2, h + t]))
        lw = 0.05
        boxes = [top]
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx = sx * (w / 2 - lw / 2)
                cy = sy * (d / 2 - lw / 2)
                boxes.append((np.array([cx - lw / 2, cy - lw / 2, 0.0]), np.array([cx + lw / 2, cy + lw / 2, h])))
        if cls_name == "desk":
            # Modesty panel + side drawer pedestal distinguishing desk from open table
            dw = 0.28
            boxes.append((np.array([w / 2 - dw, -d / 2 + 0.03, 0.12]), np.array([w / 2 - 0.02, d / 2 - 0.03, h])))
            boxes.append((np.array([-w / 2 + 0.05, -d / 2, 0.30]), np.array([w / 2 - dw, -d / 2 + 0.03, h])))
        return boxes

    raise ValueError(cls_name)


def run_synthetic_audit(tau: float = 0.035, n_per_class: int = 20) -> dict:
    """Controlled synthetic furniture audit with strict train/test shape library isolation."""
    classes = ["chair", "stool", "wall_shelf", "table", "desk"]
    rng_train = np.random.default_rng(20261)
    rng_test = np.random.default_rng(20262)

    train_shapes = [(c, _make_furniture_shape(c, rng_train)) for c in classes for _ in range(n_per_class)]
    test_shapes = [(c, _make_furniture_shape(c, rng_test)) for c in classes for _ in range(n_per_class)]

    budgets = [1, 2, 4, 8, 16, 32]
    methods = ["random", "fps_3d", "cges_oracle", "cges_labelfree", "seat_only_shared"]
    amb_counts = {m: {k: [] for k in budgets} for m in methods}
    zero_rates = {m: {k: [] for k in budgets} for m in methods}
    min_k_cges = []

    for qi, (y_true, boxes_q) in enumerate(test_shapes):
        pts = _sample_box_union(boxes_q, 512, np.random.default_rng(9000 + qi))

        # Exact distances to unseen test competitor library S_test (excluding self class)
        comp_test_idx = [j for j, (yc, _) in enumerate(test_shapes) if yc != y_true]
        d_test = np.stack([_union_surface_distance(pts, test_shapes[j][1]) for j in comp_test_idx], axis=1)  # (512, M_comp)

        # Distances to training library S_train (for leak-free CGES selection)
        d_train_all = np.stack([_union_surface_distance(pts, s[1]) for s in train_shapes], axis=1)  # (512, M_train)
        # Label-free nearest-class estimate from full 512 observed points against S_train
        mean_d_per_train = d_train_all.mean(axis=0)
        y_hat = train_shapes[int(np.argmin(mean_d_per_train))][0]

        comp_train_oracle = [j for j, (yc, _) in enumerate(train_shapes) if yc != y_true]
        comp_train_lf = [j for j, (yc, _) in enumerate(train_shapes) if yc != y_hat]

        # 1. Random order
        ord_rand = np.random.default_rng(12000 + qi).permutation(len(pts))
        # 2. 3D FPS order
        from me2503_gp.prepare import fps_order
        ord_fps = fps_order(pts, 64)
        # 3. CGES-Oracle (selected on S_train, evaluated on unseen S_test!)
        ord_oracle, _ = greedy_cges_single(d_train_all[:, comp_train_oracle], tau=tau, budget=32)
        # 4. CGES-LabelFree (uses y_hat from S_train only, evaluated on unseen S_test!)
        ord_lf, _ = greedy_cges_single(d_train_all[:, comp_train_lf], tau=tau, budget=32)
        # 5. Shared horizontal top/seat surface points (illustrating unidentifiable region!)
        top_z = pts[:, 2].max() - 0.06 if y_true in ("stool", "wall_shelf", "table", "desk") else 0.50
        seat_mask = np.abs(pts[:, 2] - (0.48 if y_true in ("chair", "stool", "wall_shelf") else 0.72)) <= 0.05
        seat_idx = np.flatnonzero(seat_mask)
        if len(seat_idx) < 32:
            seat_idx = ord_rand[:32]
        else:
            seat_idx = np.random.default_rng(15000 + qi).permutation(seat_idx)

        orders = {
            "random": ord_rand,
            "fps_3d": ord_fps,
            "cges_oracle": ord_oracle,
            "cges_labelfree": ord_lf,
            "seat_only_shared": seat_idx,
        }

        for mname, order in orders.items():
            for k in budgets:
                sel = order[:k]
                # Strict max compatibility on unseen S_test
                max_d = d_test[sel].max(axis=0)
                n_amb = int((max_d <= tau).sum())
                amb_counts[mname][k].append(n_amb)
                zero_rates[mname][k].append(1.0 if n_amb == 0 else 0.0)

        # Minimum k for zero ambiguity on unseen S_test under CGES-Oracle
        found_k = 33
        for k_try in range(1, 33):
            if (d_test[ord_oracle[:k_try]].max(axis=0) <= tau).sum() == 0:
                found_k = k_try
                break
        min_k_cges.append(found_k)

    # Exact canonical 3-object Geometry Detective check (Chair vs Stool & Wall Shelf)
    # Chair = seat + 4 legs + backrest; Stool = seat + 4 legs; Wall Shelf = seat + backrest (no legs).
    # Hence NO single point on Chair excludes both Stool and Wall Shelf -> exact 2-point minimum!
    rng_det = np.random.default_rng(42)
    chair_b = _make_furniture_shape("chair", np.random.default_rng(10))
    stool_b = [chair_b[0]] + chair_b[1:5]          # seat + 4 legs (no backrest)
    shelf_b = [chair_b[0], chair_b[5]]             # seat + upper backplate (no legs)
    chair_pts = _sample_box_union(chair_b, 512, rng_det)
    d_comp_det = np.stack([_union_surface_distance(chair_pts, stool_b), _union_surface_distance(chair_pts, shelf_b)], axis=1)
    single_zero = bool(np.any((d_comp_det > tau).all(axis=1)))
    pair_sel, pair_rem = greedy_cges_single(d_comp_det, tau=tau, budget=4)
    seat_only_idx = np.flatnonzero((chair_pts[:, 2] >= 0.44) & (chair_pts[:, 2] <= 0.51))[:8]
    seat_only_amb = int((d_comp_det[seat_only_idx].max(axis=0) <= tau).sum())

    summary = {
        "tau": tau,
        "classes": classes,
        "n_train_shapes": len(train_shapes),
        "n_test_shapes": len(test_shapes),
        "methods": {
            m: {
                str(k): {
                    "mean_amb": round(float(np.mean(amb_counts[m][k])), 3),
                    "zero_amb_pct": round(float(np.mean(zero_rates[m][k]) * 100.0), 2),
                }
                for k in budgets
            }
            for m in methods
        },
        "cges_oracle_min_k_median": float(np.median(min_k_cges)),
        "cges_oracle_min_k_mean": round(float(np.mean(min_k_cges)), 2),
        "geometry_detective_exact": {
            "singleton_solution_exists": single_zero,
            "cges_remaining_after_k1_to_k4": pair_rem.tolist(),
            "seat_only_8pts_compatible_competitors": seat_only_amb,
        },
    }
    return summary


# ---------------------------------------------------------------------------
# Track A: Real T-LESS 30 Industrial CAD Millimeter Compatibility Audit
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_point_to_cad_distances(
    pts_obj_mm: torch.Tensor,
    cad_surfaces_mm: torch.Tensor,
    chunk_q: int = 32,
) -> np.ndarray:
    """Compute exact min Euclidean distance (mm) from `(Q, P, 3)` to 30 CADs `(30, S, 3)`.

    Returns float16 array of shape `(Q, P, 30)` to keep RAM compact (~380 MB for 6398x512x30).
    """
    q_total, p_len, _ = pts_obj_mm.shape
    n_cads = cad_surfaces_mm.shape[0]
    out = np.empty((q_total, p_len, n_cads), dtype=np.float16)

    for q0 in range(0, q_total, chunk_q):
        q1 = min(q_total, q0 + chunk_q)
        pts_chunk = pts_obj_mm[q0:q1].reshape(-1, 3)  # (B*P, 3)
        chunk_d = torch.empty((len(pts_chunk), n_cads), dtype=torch.float16, device=pts_obj_mm.device)
        for c in range(n_cads):
            # (B*P, S) -> min over S
            d = torch.cdist(pts_chunk, cad_surfaces_mm[c], compute_mode="use_mm_for_euclid_dist_if_necessary")
            chunk_d[:, c] = d.amin(dim=-1).to(torch.float16)
        out[q0:q1] = chunk_d.reshape(q1 - q0, p_len, n_cads).cpu().numpy()
    return out


def _compute_gradient_saliency_orders(
    model: torch.nn.Module,
    pts_512: torch.Tensor,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute input-gradient saliency order ||d logit_yhat / d p_j||_2 on 512 points."""
    model.eval()
    orders = np.empty((len(pts_512), 128), dtype=np.int16)
    preds = np.empty(len(pts_512), dtype=np.int64)
    for off in range(0, len(pts_512), batch_size):
        xb = pts_512[off : off + batch_size].detach().clone().requires_grad_(True)
        logits = model(xb, None)
        yhat = logits.argmax(dim=1)
        preds[off : off + len(xb)] = yhat.cpu().numpy()
        score = logits.gather(1, yhat[:, None]).sum()
        model.zero_grad(set_to_none=True)
        score.backward()
        sal = xb.grad.detach().norm(dim=-1)  # (B, 512)
        top_idx = sal.topk(128, dim=1, largest=True).indices.cpu().numpy().astype(np.int16)
        orders[off : off + len(xb)] = top_idx
    return orders, preds


def run_tless_cad_audit(
    device: torch.device,
    taus_mm: list[float] = [3.0, 5.0, 8.0, 12.0],
    budgets: list[int] = [4, 8, 16, 32, 64, 128],
    max_instances: int | None = None,
) -> dict:
    """Full millimeter-accurate geometric compatibility audit & CGES on real T-LESS test parts."""
    folder = BASE / "processed" / "test"
    ext_dir = folder / "ext"
    cad_path = BASE / "cad_models" / "cad_surfaces_8192_mm.npy"
    if not cad_path.is_file():
        raise FileNotFoundError(f"Missing CAD surfaces: {cad_path}. Run prepare_ext.py first.")

    cad_np = np.load(cad_path)  # (30, 8192, 3) in mm
    xyz_all = np.load(folder / "xyz.npy")  # (N, 2048, 3) in 100mm centered
    cc_fps = np.load(folder / "cc_fps.npy")  # (N, 512)
    uv_2dfps = np.load(ext_dir / "uv_2dfps.npy")
    rand_idx = np.load(ext_dir / "rand_idx.npy")
    centroids_mm = np.load(ext_dir / "centroids_mm.npy")  # (N, 3)
    pose_R = np.load(ext_dir / "pose_R.npy")  # (N, 3, 3)
    pose_t = np.load(ext_dir / "pose_t_mm.npy")  # (N, 3)
    labels = np.load(folder / "labels.npy")  # (N,)

    # Load flagship 64-pt predictions from bundled test_predictions.npz
    bundled_preds = np.load(PROJECT / "results" / "test_predictions.npz")
    tri64_preds = [bundled_preds[f"cell_noise__tri_ppf_local__cc_fps__k64__seed{s}"] for s in (17, 42, 73)]
    xyz64_preds = [bundled_preds[f"cell_noise__xyz_local__cc_fps__k64__seed{s}"] for s in (17, 42, 73)]
    dgcnn128_preds = [bundled_preds[f"noise__dgcnn_xyz__cc_fps__k128__seed{s}"] for s in (17, 42, 73)]

    n_total = len(labels) if max_instances is None else min(max_instances, len(labels))
    sel_q = np.arange(n_total)

    # Work on the 512 CC+FPS observed pool per test instance (clean, outlier-free observed points)
    idx512 = cc_fps[sel_q].astype(np.int64)
    pts_512_100mm = xyz_all[sel_q[:, None], idx512]  # (Q, 512, 3)
    pts_512_cam_mm = pts_512_100mm.astype(np.float64) * 100.0 + centroids_mm[sel_q, None, :].astype(np.float64)
    # Transform camera-frame observed surface points into canonical CAD frame: p_obj = R^T (p_cam - t)
    rel = pts_512_cam_mm - pose_t[sel_q, None, :].astype(np.float64)
    pts_512_obj_mm = np.einsum("qij,qpi->qpj", pose_R[sel_q].astype(np.float64), rel).astype(np.float32)

    t0 = time.perf_counter()
    pts_t = torch.as_tensor(pts_512_obj_mm, device=device)
    cad_t = torch.as_tensor(cad_np, device=device)
    dist_512 = _compute_point_to_cad_distances(pts_t, cad_t, chunk_q=32)  # (Q, 512, 30) fp16
    dist_elapsed = time.perf_counter() - t0

    # Pose alignment sanity diagnostic: distance of observed surface points to their OWN ground-truth CAD
    self_d = dist_512[np.arange(n_total), :, labels[sel_q]].astype(np.float32)  # (Q, 512)
    self_fit_stats = {
        "median_point_to_gt_cad_mm": round(float(np.median(self_d)), 3),
        "p90_point_to_gt_cad_mm": round(float(np.percentile(self_d, 90)), 3),
        "p95_point_to_gt_cad_mm": round(float(np.percentile(self_d, 95)), 3),
        "mean_point_to_gt_cad_mm": round(float(np.mean(self_d)), 3),
        "distance_compute_seconds": round(dist_elapsed, 2),
    }
    print("T-LESS CAD pose alignment sanity:", json.dumps(self_fit_stats), flush=True)

    # Also build Gradient Saliency order using bundled seed-17 tri_ppf_local checkpoint
    ckpt17 = PROJECT / "checkpoints" / "geometry64_seed17.pt"
    state17 = torch.load(ckpt17, map_location=device, weights_only=True)
    m17 = build_ext_model("tri_ppf_local").to(device).eval()
    m17.load_state_dict(state17["state_dict"] if "state_dict" in state17 else state17["model"])
    grad_ord, _ = _compute_gradient_saliency_orders(m17, torch.as_tensor(pts_512_100mm, device=device))

    # Build 2D-FPS & Random orders within the same 512-point pool for exact matched comparison
    from me2503_gp.ext.selectors import extract_uv_rays, fps_2d_order
    ord_rand_512 = np.stack([np.random.default_rng(50000 + i).permutation(512)[:128] for i in range(n_total)], axis=0)
    ord_fps_512 = np.broadcast_to(np.arange(128, dtype=np.int32)[None, :], (n_total, 128)).copy()
    ord_2dfps_512 = np.empty((n_total, 128), dtype=np.int32)
    for i in range(n_total):
        uv_i = extract_uv_rays(pts_512_100mm[i], centroids_mm[i])
        ord_2dfps_512[i] = fps_2d_order(uv_i, 128)

    # Label-free class hypothesis from bundled seed-17 tri_ppf_local 64-pt prediction
    yhat_lf = tri64_preds[0][sel_q]
    y_true = labels[sel_q]

    # Run audit across each tolerance tau
    tau_results = {}
    cges_latency_ms = None
    cges_cls_eval = {}

    for tau in taus_mm:
        # Build competitor distance tensors (Q, 512, 29) for Oracle (excl y_true) and LabelFree (excl yhat_lf)
        comp_oracle = np.empty((n_total, 512, 29), dtype=np.float32)
        comp_lf = np.empty((n_total, 512, 29), dtype=np.float32)
        all_cls = np.arange(30)
        for i in range(n_total):
            comp_oracle[i] = dist_512[i][:, all_cls != y_true[i]]
            comp_lf[i] = dist_512[i][:, all_cls != yhat_lf[i]]

        # GPU batched submodular greedy CGES (Oracle & LabelFree)
        cges_ord_oracle = np.empty((n_total, 128), dtype=np.int32)
        cges_ord_lf = np.empty((n_total, 128), dtype=np.int32)
        t_cges0 = time.perf_counter()
        for off in range(0, n_total, 256):
            dc_o = torch.as_tensor(comp_oracle[off : off + 256], device=device)
            sel_o, _ = greedy_cges_batch_gpu(dc_o, tau=tau, budget=128)
            cges_ord_oracle[off : off + len(dc_o)] = sel_o.cpu().numpy()
            dc_l = torch.as_tensor(comp_lf[off : off + 256], device=device)
            sel_l, _ = greedy_cges_batch_gpu(dc_l, tau=tau, budget=128)
            cges_ord_lf[off : off + len(dc_l)] = sel_l.cpu().numpy()
        torch.cuda.synchronize(device)
        if tau == 5.0:
            cges_latency_ms = round((time.perf_counter() - t_cges0) * 1000.0 / (2 * n_total), 4)

        strategies = {
            "random": ord_rand_512,
            "uv_2dfps": ord_2dfps_512,
            "cc_fps": ord_fps_512,
            "grad_saliency": grad_ord,
            "cges_oracle": cges_ord_oracle,
            "cges_labelfree": cges_ord_lf,
        }

        strat_out = {}
        for sname, s_ord in strategies.items():
            strat_out[sname] = {}
            for k in budgets:
                # Gather (Q, k, 29) distances to TRUE competing CAD parts (even for cges_labelfree!)
                sel_k = s_ord[:, :k]
                dk = comp_oracle[np.arange(n_total)[:, None], sel_k]  # (Q, k, 29)
                d_max = dk.max(axis=1)  # (Q, 29)
                d_q95 = np.quantile(dk, 0.95, axis=1)  # (Q, 29)
                amb_max = (d_max <= tau).sum(axis=1)
                amb_q95 = (d_q95 <= tau).sum(axis=1)

                entry = {
                    "max_mean_amb": round(float(amb_max.mean()), 3),
                    "max_zero_amb_pct": round(float((amb_max == 0).mean() * 100.0), 2),
                    "max_any_amb_pct": round(float((amb_max > 0).mean() * 100.0), 2),
                    "q95_mean_amb": round(float(amb_q95.mean()), 3),
                    "q95_zero_amb_pct": round(float((amb_q95 == 0).mean() * 100.0), 2),
                    "q95_any_amb_pct": round(float((amb_q95 > 0).mean() * 100.0), 2),
                }

                # Paradox rate at K=64 against bundled classifiers
                if k == 64 and sname == "cc_fps":
                    for mlabel, plist in [("tri_ppf_64", tri64_preds), ("xyz_64", xyz64_preds)]:
                        corr = np.mean([(pr[sel_q] == y_true) for pr in plist], axis=0) >= 0.5
                        entry[f"paradox_max_given_{mlabel}_correct_pct"] = round(
                            float((amb_max[corr] > 0).mean() * 100.0), 2
                        )
                        entry[f"paradox_q95_given_{mlabel}_correct_pct"] = round(
                            float((amb_q95[corr] > 0).mean() * 100.0), 2
                        )
                        entry[f"acc_when_zero_amb_q95_{mlabel}_pct"] = (
                            round(float(corr[amb_q95 == 0].mean() * 100.0), 2) if (amb_q95 == 0).any() else None
                        )
                        entry[f"acc_when_amb_q95_{mlabel}_pct"] = (
                            round(float(corr[amb_q95 > 0].mean() * 100.0), 2) if (amb_q95 > 0).any() else None
                        )

                strat_out[sname][str(k)] = entry

        # 30x30 Geometric Ambiguity Matrix (for cc_fps at K=64) vs Neural Confusion Matrix correlation
        sel64 = ord_fps_512[:, :64]
        d64_all = dist_512[np.arange(n_total)[:, None], sel64].astype(np.float32)  # (Q, 64, 30)
        q95_64 = np.quantile(d64_all, 0.95, axis=1)  # (Q, 30)
        max_64 = d64_all.max(axis=1)  # (Q, 30)

        geom_mat_q95 = np.zeros((30, 30), dtype=np.float64)
        geom_mat_max = np.zeros((30, 30), dtype=np.float64)
        for c in range(30):
            mc = y_true == c
            if mc.any():
                geom_mat_q95[c] = (q95_64[mc] <= tau).mean(axis=0)
                geom_mat_max[c] = (max_64[mc] <= tau).mean(axis=0)

        # Neural confusion rate matrix (row-normalized off-diagonal)
        conf_tri = np.zeros((30, 30), dtype=np.float64)
        for pr in tri64_preds:
            for t_i, p_i in zip(y_true, pr[sel_q]):
                conf_tri[int(t_i), int(p_i)] += 1.0
        conf_tri /= len(tri64_preds)
        conf_rate = conf_tri / np.maximum(conf_tri.sum(axis=1, keepdims=True), 1.0)

        off = ~np.eye(30, dtype=bool)
        rho_q95, p_q95 = spearmanr(geom_mat_q95[off], conf_rate[off])
        rho_max, p_max = spearmanr(geom_mat_max[off], conf_rate[off])

        # Also evaluate classification accuracy when feeding 64 CGES points into bundled tri_ppf_local
        if tau == 5.0:
            for sname, s_ord in [
                ("cc_fps", ord_fps_512),
                ("random", ord_rand_512),
                ("grad_saliency", grad_ord),
                ("cges_oracle", cges_ord_oracle),
                ("cges_labelfree", cges_ord_lf),
            ]:
                x_sel = torch.as_tensor(pts_512_100mm[np.arange(n_total)[:, None], s_ord[:, :64]], device=device)
                mas = []
                for seed in (17, 42, 73):
                    st = torch.load(PROJECT / "checkpoints" / f"geometry64_seed{seed}.pt", map_location=device, weights_only=True)
                    m = build_ext_model("tri_ppf_local").to(device).eval()
                    m.load_state_dict(st["state_dict"] if "state_dict" in st else st["model"])
                    pr = torch.cat([m(b, None).argmax(1).cpu() for b in x_sel.split(64)]).numpy()
                    mas.append(metrics(pr, y_true)["macro_accuracy"] * 100.0)
                cges_cls_eval[sname] = {
                    "tri_ppf_64_zero_shot_macro_pct": round(float(np.mean(mas)), 2),
                    "sd_pct": round(float(np.std(mas, ddof=1)), 2),
                }

        tau_results[f"tau_{tau}mm"] = {
            "strategies": strat_out,
            "confusion_vs_ambiguity_spearman": {
                "q95_rho": round(float(rho_q95), 4) if np.isfinite(rho_q95) else None,
                "q95_p": float(p_q95) if np.isfinite(p_q95) else None,
                "max_rho": round(float(rho_max), 4) if np.isfinite(rho_max) else None,
                "max_p": float(p_max) if np.isfinite(p_max) else None,
            },
            "top_geometrically_ambiguous_pairs_q95": sorted(
                [
                    {
                        "true_obj_id": i + 1,
                        "comp_obj_id": j + 1,
                        "compat_rate_pct": round(float(geom_mat_q95[i, j] * 100.0), 2),
                        "neural_conf_rate_pct": round(float(conf_rate[i, j] * 100.0), 2),
                    }
                    for i in range(30)
                    for j in range(30)
                    if i != j and geom_mat_q95[i, j] > 0.01
                ],
                key=lambda x: x["compat_rate_pct"],
                reverse=True,
            )[:20],
        }

    return {
        "n_instances": int(n_total),
        "taus_mm": taus_mm,
        "budgets": budgets,
        "self_fit_pose_sanity": self_fit_stats,
        "cges_gpu_greedy_ms_per_instance_after_cdist": cges_latency_ms,
        "zero_shot_tri_ppf_eval_on_selected_k64_tau5": cges_cls_eval,
        "by_tau": tau_results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Ext-6 geometric compatibility audit & CGES.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-tless", action="store_true")
    p.add_argument("--skip-synthetic", action="store_true")
    p.add_argument("--max-instances", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "ext")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    if not args.skip_synthetic:
        out["synthetic_furniture"] = run_synthetic_audit(tau=0.035, n_per_class=20)
        print("Synthetic audit complete.", flush=True)
    if not args.skip_tless:
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        out["tless_cad_audit"] = run_tless_cad_audit(device=device, max_instances=args.max_instances)
        print("T-LESS CAD audit complete.", flush=True)

    (args.out_dir / "ext6_geometric_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": "ok", "out": str(args.out_dir / "ext6_geometric_audit.json")}))


if __name__ == "__main__":
    main()
