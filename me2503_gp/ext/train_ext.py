"""Extended controlled trainer supporting all TSG-3D incremental experiments.

Preserves exact ME2503-GP training protocol (AdamW lr=1.5e-3, wd=1e-4, cosine
decay to 1e-5, 240 epochs, batch_size=128, BF16 train, FP32 eval, val macro
checkpoint selection, seeds 17/42/73) while adding:
  - Budgets K in {16, 32, 64, 128, 512, 2048(all_valid with mask)}
  - Input modes: metric_xyz, scale_free_xyz, u_norm, u_ang
  - Selectors: cc_fps, uv_2dfps, random, raw_fps, sor_fps, all_valid
  - Large-pool Voronoi cell augmentation (`cell_noise_full`) & extra models
    (`tri_ppf_large_local`, `tri_ppf_multi_local`) for K=64->128 diagnosis.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from me2503_gp.checkpoints import atomic_save, restore_state, save_state
from me2503_gp.config import BASE, ROOT
from me2503_gp.coverage import make_cells, sample_cells
from me2503_gp.geometry_extra import build_model as build_extra_model
from me2503_gp.metrics import macro_accuracy, metrics
from me2503_gp.models import MODELS as CORE_MODELS, build_model as build_core_model
from me2503_gp.ops import gather

EXT_MODELS = CORE_MODELS + ["tri_ppf_large_local", "tri_ppf_multi_local"]
INPUT_MODES = ["metric_xyz", "scale_free_xyz", "u_norm", "u_ang"]
SELECTORS = ["cc_fps", "uv_2dfps", "random", "raw_fps", "sor_fps", "all_valid"]
RECIPES = ["noise", "cell_noise", "cell_noise_full", "u_rot2d_noise", "no_rot_noise"]


def build_ext_model(kind: str) -> torch.nn.Module:
    if kind in CORE_MODELS:
        return build_core_model(kind)
    return build_extra_model(kind)


def ext_run_dir(
    model: str,
    input_mode: str,
    selector: str,
    budget: int,
    seed: int,
    recipe: str,
) -> Path:
    return ROOT / "ext" / input_mode / selector / recipe / model / f"k{budget}" / f"seed{seed}"


def _normalize_batch_np(arr: np.ndarray, input_mode: str) -> np.ndarray:
    """Apply strict input-mode normalization per instance on `(N, K, C)`."""
    if input_mode == "metric_xyz":
        # Preserves 100mm physical scale; models call center_input() internally
        return arr.astype(np.float32)
    if input_mode == "scale_free_xyz":
        centered = arr.astype(np.float64) - arr.mean(axis=1, keepdims=True, dtype=np.float64)
        rad = np.linalg.norm(centered, axis=2, keepdims=True).max(axis=1, keepdims=True)
        return (centered / np.maximum(rad, 1e-8)).astype(np.float32)
    if input_mode == "u_norm":
        # arr is (N, K, 2) normalized ray coordinates; strictly 2D-only normalization
        centered = arr.astype(np.float64) - arr.mean(axis=1, keepdims=True, dtype=np.float64)
        rad = np.linalg.norm(centered, axis=2, keepdims=True).max(axis=1, keepdims=True)
        scaled = centered / np.maximum(rad, 1e-8)
        out = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.float32)
        out[:, :, :2] = scaled.astype(np.float32)
        return out
    if input_mode == "u_ang":
        centered = arr.astype(np.float64) - arr.mean(axis=1, keepdims=True, dtype=np.float64)
        out = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.float32)
        out[:, :, :2] = (centered * 10.0).astype(np.float32)
        return out
    raise ValueError(input_mode)


def load_ext_split(
    split: str,
    input_mode: str,
    selector: str,
    budget: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Load split tensor `(N, K, 3)`, optional valid mask `(N, K)`, and labels `(N,)`."""
    folder = BASE / "processed" / split
    ext_dir = folder / "ext"
    labels = np.load(folder / "labels.npy")

    if selector == "all_valid":
        counts = np.load(folder / "counts.npy")
        if input_mode in ("u_norm", "u_ang"):
            src = np.load(ext_dir / "uv_rays.npy")
            k_max = min(budget, src.shape[1])
            src = src[:, :k_max, :]
            mask_np = np.arange(k_max)[None, :] < counts[:, None]
            out = np.zeros((len(src), k_max, 3), dtype=np.float32)
            for i in range(len(src)):
                n = int(min(counts[i], k_max))
                uv = src[i, :n].astype(np.float64)
                c = uv - uv.mean(axis=0, keepdims=True)
                if input_mode == "u_norm":
                    r = max(float(np.linalg.norm(c, axis=1).max()), 1e-8)
                    out[i, :n, :2] = (c / r).astype(np.float32)
                else:
                    out[i, :n, :2] = (c * 10.0).astype(np.float32)
            return (
                torch.as_tensor(out, device=device),
                torch.as_tensor(mask_np, device=device),
                torch.as_tensor(labels, device=device),
            )
        src = np.load(folder / "xyz.npy")
        k_max = min(budget, src.shape[1])
        src = src[:, :k_max, :].astype(np.float32)
        mask_np = np.arange(k_max)[None, :] < counts[:, None]
        if input_mode == "scale_free_xyz":
            out = np.zeros_like(src)
            for i in range(len(src)):
                n = int(min(counts[i], k_max))
                pts = src[i, :n].astype(np.float64)
                c = pts - pts.mean(axis=0, keepdims=True)
                r = max(float(np.linalg.norm(c, axis=1).max()), 1e-8)
                out[i, :n] = (c / r).astype(np.float32)
            src = out
        return (
            torch.as_tensor(src, device=device),
            torch.as_tensor(mask_np, device=device),
            torch.as_tensor(labels, device=device),
        )

    if not 8 <= budget <= 512:
        raise ValueError(f"Fixed selector budget must be in [8, 512], got {budget}")

    idx_map = {
        "cc_fps": folder / "cc_fps.npy",
        "uv_2dfps": ext_dir / "uv_2dfps.npy",
        "random": ext_dir / "rand_idx.npy",
        "raw_fps": ext_dir / "raw_fps.npy",
        "sor_fps": ext_dir / "sor_fps.npy",
    }
    indices = np.load(idx_map[selector])[:, :budget].astype(np.int64)
    if input_mode in ("u_norm", "u_ang"):
        if selector not in ("uv_2dfps", "random"):
            raise ValueError(f"Zero-depth-leakage U_b requires depth-blind selector (uv_2dfps or random), got {selector}")
        src = np.load(ext_dir / "uv_rays.npy")
        gathered = src[np.arange(len(src))[:, None], indices]
    else:
        src = np.load(folder / "xyz.npy")
        gathered = src[np.arange(len(src))[:, None], indices]

    x_np = _normalize_batch_np(gathered, input_mode)
    return (
        torch.as_tensor(x_np, device=device),
        None,
        torch.as_tensor(labels, device=device),
    )


def _load_full_cc_pool(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Load `cc_full` pool (up to 2048 points per instance) for large-pool Voronoi cell sampling."""
    folder = BASE / "processed" / "train"
    xyz = np.load(folder / "xyz.npy")
    cc_full = np.load(folder / "cc_full.npy")  # (N, 2048), -1 padded
    valid = cc_full >= 0
    safe_idx = np.where(valid, cc_full, 0).astype(np.int64)
    pts = xyz[np.arange(len(xyz))[:, None], safe_idx].astype(np.float32)
    return torch.as_tensor(pts, device=device), torch.as_tensor(valid, device=device)


@torch.no_grad()
def _make_cells_masked(
    pool_pts: torch.Tensor,
    pool_valid: torch.Tensor,
    anchors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign each valid point in `pool_pts` (up to 2048) to nearest of `K` anchors."""
    k = anchors.shape[1]
    orders, counts = [], []
    for x, m, a in zip(pool_pts.split(128), pool_valid.split(128), anchors.split(128)):
        d = torch.cdist(x.float(), a.float(), compute_mode="donot_use_mm_for_euclid_dist")  # (B, P, K)
        cell = d.argmin(-1)  # (B, P)
        # Put invalid points into dummy cell K so they sort to the end
        cell_masked = torch.where(m, cell, torch.full_like(cell, k))
        cnt = torch.zeros(len(x), k + 1, dtype=torch.long, device=x.device)
        cnt.scatter_add_(1, cell_masked, torch.ones_like(cell_masked))
        cnt_k = cnt[:, :k]
        # Guarantee non-empty cells (anchor itself is always valid in cc_full)
        if not bool((cnt_k > 0).all()):
            raise ValueError("Empty Voronoi cell in masked full pool")
        orders.append(cell_masked.argsort(dim=1, stable=True))
        counts.append(cnt_k)
    order = torch.cat(orders)
    count = torch.cat(counts)
    start = count.cumsum(1) - count
    return order, count, start


@torch.no_grad()
def _eval_fp32(
    model: torch.nn.Module,
    x: torch.Tensor,
    mask: torch.Tensor | None,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    preds = []
    for off in range(0, len(x), batch_size):
        xb = x[off : off + batch_size]
        mb = mask[off : off + batch_size] if mask is not None else None
        preds.append(model(xb, mb).argmax(1).cpu())
    return torch.cat(preds).numpy()


def main() -> None:
    p = argparse.ArgumentParser(description="TSG-3D extended controlled training runner.")
    p.add_argument("--model", choices=EXT_MODELS, required=True)
    p.add_argument("--input-mode", choices=INPUT_MODES, default="metric_xyz")
    p.add_argument("--selector", choices=SELECTORS, default="cc_fps")
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=240)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--recipe", choices=RECIPES, default="noise")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Training requires CUDA")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_device(device)

    out = ext_run_dir(args.model, args.input_mode, args.selector, args.budget, args.seed, args.recipe)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)

    if (out / "test_metrics.json").exists():
        print("Already complete:", out, flush=True)
        return

    x, mask, y = load_ext_split("train", args.input_mode, args.selector, args.budget, device)
    vx, vm, vy = load_ext_split("val", args.input_mode, args.selector, args.budget, device)

    use_cell = args.recipe in ("cell_noise", "cell_noise_full")
    if use_cell:
        if args.input_mode not in ("metric_xyz", "scale_free_xyz") or args.selector == "all_valid":
            raise ValueError("Cell recipes apply to fixed-K 3D selectors only")
        if args.recipe == "cell_noise_full":
            pool_pts, pool_valid = _load_full_cc_pool(device)
            cell_order, cell_count, cell_start = _make_cells_masked(pool_pts, pool_valid, x)
            source = pool_pts
        else:
            source, _, _ = load_ext_split("train", "metric_xyz", args.selector, 512, device)
            cell_order, cell_count, cell_start = make_cells(source, args.budget)

    model = build_ext_model(args.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)

    code_sha = {
        str(q.name): hashlib.sha256(q.read_bytes()).hexdigest()
        for q in Path(__file__).parent.glob("*.py")
    }
    run_meta = {
        **vars(args),
        "task": "T-LESS 30-part TSG-3D extension",
        "parameters": int(sum(param.numel() for param in model.parameters())),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device),
        "code_sha256_at_start": code_sha,
    }
    (out / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")
    print(json.dumps(run_meta), flush=True)

    first, best, best_epoch, elapsed = restore_state(out, model, opt, sched, device)
    if best is None:
        best = -1.0
    start = time.monotonic() - elapsed
    is_2d = args.input_mode in ("u_norm", "u_ang")

    for epoch in range(first, args.epochs):
        g = torch.Generator(device=device)
        g.manual_seed(args.seed * 100000 + epoch)
        t0 = time.monotonic()
        model.train()
        loss_sum = 0.0
        correct = 0
        seen = 0

        for ids in torch.randperm(len(y), device=device, generator=g).split(args.batch_size):
            if len(ids) < 2:
                continue
            if use_cell:
                chosen = sample_cells(cell_order, cell_count, cell_start, ids, g)
                xx = source[ids[:, None], chosen]
                if args.input_mode == "scale_free_xyz":
                    c = xx - xx.mean(1, keepdim=True)
                    r = c.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-8)
                    xx = c / r
            else:
                xx = x[ids]

            if args.recipe == "no_rot_noise":
                sigma = torch.rand((len(ids), 1, 1), device=device, generator=g) * 0.01
                noise = torch.randn(xx.shape, device=device, generator=g) * sigma
                if is_2d:
                    noise[..., 2] = 0.0
                xx = xx + noise
            elif is_2d or args.recipe == "u_rot2d_noise":
                # Geometry-preserving 2D in-plane rotation + 2D jitter; 3rd channel strictly 0
                theta = torch.rand((len(ids),), device=device, generator=g) * (2.0 * np.pi)
                cs, sn = theta.cos(), theta.sin()
                rot = torch.zeros((len(ids), 3, 3), device=device, dtype=xx.dtype)
                rot[:, 0, 0] = cs
                rot[:, 0, 1] = -sn
                rot[:, 1, 0] = sn
                rot[:, 1, 1] = cs
                rot[:, 2, 2] = 1.0
                sigma = torch.rand((len(ids), 1, 1), device=device, generator=g) * 0.01
                noise = torch.randn(xx.shape, device=device, generator=g) * sigma
                noise[..., 2] = 0.0
                xx = torch.bmm(xx, rot) + noise
                xx[..., 2] = 0.0
            else:
                # Standard SO(3) rotation + Uniform(0, 1mm) isotropic jitter
                q = torch.randn((len(ids), 4), device=device, generator=g)
                q = q / q.norm(dim=1, keepdim=True)
                w, a, b, c = q.unbind(1)
                rot = torch.stack(
                    (
                        1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w),
                        2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w),
                        2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b),
                    ),
                    1,
                ).reshape(-1, 3, 3)
                sigma = torch.rand((len(ids), 1, 1), device=device, generator=g) * 0.01
                xx = torch.bmm(xx, rot) + torch.randn(xx.shape, device=device, generator=g) * sigma

            mm = mask[ids] if mask is not None else None
            if mm is not None:
                xx = xx.masked_fill(~mm[..., None], 0.0)

            opt.zero_grad(set_to_none=True)
            target = y[ids]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xx, mm)
                loss = torch.nn.functional.cross_entropy(logits, target)
                if hasattr(model, "auxiliary_loss"):
                    loss = loss + model.auxiliary_loss()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(target)
            seen += len(target)
            correct += int((logits.argmax(1) == target).sum())

        model.eval()
        pred = []
        with torch.no_grad():
            for off in range(0, len(vy), args.batch_size):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(
                        vx[off : off + args.batch_size],
                        vm[off : off + args.batch_size] if vm is not None else None,
                    )
                pred.append(z.argmax(1))
        score = macro_accuracy(torch.cat(pred), vy)
        if score > best:
            best = score
            best_epoch = epoch + 1
            atomic_save({"model": model.state_dict(), "run": run_meta, "epoch": best_epoch}, out / "best.pt")
        sched.step()
        row = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "val_macro_accuracy": score,
            "best_score": best,
            "best_epoch": best_epoch,
            "seconds": time.monotonic() - t0,
            "elapsed_seconds": time.monotonic() - start,
        }
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if epoch % 20 == 0 or epoch + 1 == args.epochs:
            print(json.dumps(row), flush=True)
        if (epoch + 1) % 20 == 0 or epoch + 1 == args.epochs:
            save_state(out, model, opt, sched, epoch + 1, best, best_epoch, row["elapsed_seconds"], device)

    # Final FP32 evaluation on val & test using best checkpoint
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    val_pred = _eval_fp32(model, vx, vm, batch_size=64)
    val_row = {**run_meta, "split": "val", **metrics(val_pred, vy.cpu().numpy())}
    (out / "val_metrics.json").write_text(json.dumps(val_row, indent=2) + "\n")

    tx, tm, ty = load_ext_split("test", args.input_mode, args.selector, args.budget, device)
    test_pred = _eval_fp32(model, tx, tm, batch_size=64)
    test_labels = ty.cpu().numpy()
    test_row = {**run_meta, "split": "test", **metrics(test_pred, test_labels)}
    np.savez_compressed(out / "test_predictions.npz", predictions=test_pred, labels=test_labels)
    (out / "test_metrics.json").write_text(json.dumps(test_row, indent=2) + "\n")
    (out / "summary.json").write_text(
        json.dumps(
            {
                **run_meta,
                "best_val_bf16": best,
                "best_epoch": best_epoch,
                "val_macro_fp32": val_row["macro_accuracy"],
                "test_macro_fp32": test_row["macro_accuracy"],
                "test_oa_fp32": test_row["accuracy"],
                "seconds": time.monotonic() - start,
                "status": "complete",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "complete": str(out),
                "test_macro_pct": round(test_row["macro_accuracy"] * 100.0, 2),
                "test_oa_pct": round(test_row["accuracy"] * 100.0, 2),
                "elapsed_s": round(time.monotonic() - start, 1),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
