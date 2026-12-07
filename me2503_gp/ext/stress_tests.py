"""Ext-5: Failure-boundary stress tests (ZERO retraining!).

Evaluates bundled and newly trained 3-seed checkpoints under controlled single-factor
perturbations on the 6,398 T-LESS test instances:
  1. Depth sensor noise corruption: sigma_z in {0, 1, 2, 5, 10, 15, 20} mm
     (applied both isotropically and along camera optical Z-axis).
  2. Random retained-point dropout: drop in {0%, 15%, 30%, 50%}.
  3. Controlled partial occlusion (half-space cutting plane removing {0%, 20%, 35%, 50%}
     of observed visible cloud before FPS re-selection).
  4. Real BOP `visib_fract` occlusion stratification.
  5. Exact SO(3) rotation invariance check for any newly trained extension models.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from me2503_gp.config import BASE, PROJECT, ROOT
from me2503_gp.evaluate import rotation as det_rotation
from me2503_gp.ext.train_ext import build_ext_model, ext_run_dir, load_ext_split
from me2503_gp.metrics import metrics
from me2503_gp.models import fps as gpu_fps


@torch.no_grad()
def _predict_batch(model: torch.nn.Module, x: torch.Tensor, mask: torch.Tensor | None = None, batch_size: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for off in range(0, len(x), batch_size):
        xb = x[off : off + batch_size]
        mb = mask[off : off + batch_size] if mask is not None else None
        out.append(model(xb, mb).argmax(1).cpu())
    return torch.cat(out).numpy()


def _load_ckpt(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    state = torch.load(path, map_location=device, weights_only=True)
    cfg = state.get("run", state)
    model = build_ext_model(cfg["model"]).to(device).eval()
    sd = state["state_dict"] if "state_dict" in state else state["model"]
    model.load_state_dict(sd)
    return model, cfg


def _apply_sensor_noise(
    x: torch.Tensor,
    sigma_mm: float,
    input_mode: str,
    seed: int = 70001,
    z_only: bool = False,
) -> torch.Tensor:
    if sigma_mm <= 0:
        return x
    if input_mode in ("u_norm", "u_ang"):
        # Depth noise does NOT affect projection-only U_b! (Key crossover property!)
        return x
    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    sigma_units = sigma_mm / 100.0  # 1 unit = 100 mm
    if input_mode == "scale_free_xyz":
        # Approximate scale conversion: typical T-LESS part radius ~ 60 mm -> 0.6 units
        sigma_units = sigma_mm / 60.0
    noise = torch.randn(x.shape, device=x.device, generator=gen) * sigma_units
    if z_only:
        noise[..., :2] = 0.0
    return x + noise


def _apply_point_dropout(x: torch.Tensor, drop_frac: float, seed: int = 70002) -> torch.Tensor:
    if drop_frac <= 0:
        return x
    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    n, k, _ = x.shape
    keep_k = max(4, int(round(k * (1.0 - drop_frac))))
    perm = torch.rand(n, k, device=x.device, generator=gen).argsort(dim=1)
    kept = perm[:, :keep_k]
    # Resample with replacement from kept indices to keep fixed-K tensor shape
    rep = torch.randint(0, keep_k, (n, k - keep_k), device=x.device, generator=gen)
    pad_idx = kept.gather(1, rep)
    full_idx = torch.cat([kept, pad_idx], dim=1)
    return x.gather(1, full_idx[..., None].expand(-1, -1, 3))


@torch.no_grad()
def _build_occluded_clouds(
    pool_512: torch.Tensor,
    budget: int,
    occ_frac: float,
    input_mode: str,
    seed: int = 70003,
) -> torch.Tensor:
    """Remove `occ_frac` of the 512-point surface along a random cutting plane, then FPS `budget`."""
    if occ_frac <= 0:
        out = pool_512[:, :budget, :]
    else:
        gen = torch.Generator(device=pool_512.device)
        gen.manual_seed(seed)
        n, p, _ = pool_512.shape
        axis = torch.randn((n, 3), device=pool_512.device, generator=gen)
        if input_mode in ("u_norm", "u_ang"):
            axis[:, 2] = 0.0
        axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-8)
        proj = (pool_512 * axis[:, None, :]).sum(dim=-1)
        keep_n = max(budget, int(round(p * (1.0 - occ_frac))))
        keep_idx = proj.topk(keep_n, dim=1, largest=True).indices
        surviving = pool_512.gather(1, keep_idx[..., None].expand(-1, -1, 3))
        # Re-select `budget` points via GPU FPS in chunked batches
        selected_chunks = []
        for chunk in surviving.split(256):
            fi = gpu_fps(chunk, budget)
            selected_chunks.append(chunk.gather(1, fi[..., None].expand(-1, -1, 3)))
        out = torch.cat(selected_chunks, dim=0)

    if input_mode == "scale_free_xyz":
        c = out - out.mean(1, keepdim=True)
        r = c.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-8)
        return c / r
    if input_mode == "u_norm":
        c = out[..., :2] - out[..., :2].mean(1, keepdim=True)
        r = c.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp_min(1e-8)
        res = torch.zeros_like(out)
        res[..., :2] = c / r
        return res
    return out


def discover_checkpoint_groups() -> dict[str, dict]:
    """Collect released 64-pt geometry checkpoints + all completed ext checkpoints."""
    groups: dict[str, dict] = {}

    # 1. Bundled flagship 64-pt tri_ppf_local checkpoints
    bundled = [PROJECT / "checkpoints" / f"geometry64_seed{s}.pt" for s in (17, 42, 73)]
    if all(p.is_file() for p in bundled):
        groups["tri_ppf_local__metric_xyz__cc_fps__k64"] = {
            "ckpts": bundled,
            "input_mode": "metric_xyz",
            "selector": "cc_fps",
            "budget": 64,
        }

    # 2. All completed checkpoints under ME2503_RUN_ROOT/ext/
    ext_root = ROOT / "ext"
    if ext_root.is_dir():
        for best_pt in sorted(ext_root.rglob("best.pt")):
            run_json = best_pt.parent / "run.json"
            if not run_json.is_file():
                continue
            cfg = json.loads(run_json.read_text())
            gname = f"{cfg['model']}__{cfg['input_mode']}__{cfg['selector']}__{cfg['recipe']}__k{cfg['budget']}"
            if gname not in groups:
                groups[gname] = {
                    "ckpts": [],
                    "input_mode": cfg["input_mode"],
                    "selector": cfg["selector"],
                    "budget": int(cfg["budget"]),
                }
            groups[gname]["ckpts"].append(best_pt)

    # 3. Also check if teammate's full panel runs exist under ME2503_RUN_ROOT/cell_noise or noise
    for recipe in ("cell_noise", "noise"):
        for model in ("xyz_local", "dgcnn_xyz", "dgcnn_tri_ppf", "pointnet_full", "pointnet2_knn"):
            for budget in (32, 64, 128):
                cand = [ROOT / recipe / model / "cc_fps" / f"k{budget}" / f"seed{s}" / "best.pt" for s in (17, 42, 73)]
                if all(p.is_file() for p in cand):
                    gname = f"{model}__metric_xyz__cc_fps__{recipe}__k{budget}"
                    groups[gname] = {
                        "ckpts": cand,
                        "input_mode": "metric_xyz",
                        "selector": "cc_fps",
                        "budget": budget,
                    }
    return groups


def main() -> None:
    p = argparse.ArgumentParser(description="Ext-5 stress tests on trained checkpoints.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--only", nargs="*", default=None, help="Optional substring filter on group names")
    p.add_argument("--out-dir", type=Path, default=PROJECT / "results" / "ext")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    groups = discover_checkpoint_groups()
    if args.only:
        groups = {k: v for k, v in groups.items() if any(tok in k for tok in args.only)}

    noise_sigmas = [0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    drop_fracs = [0.0, 0.15, 0.30, 0.50]
    occ_fracs = [0.0, 0.20, 0.35, 0.50]

    visib_path = BASE / "processed" / "test" / "ext" / "visib_fract.npy"
    visib = np.load(visib_path) if visib_path.is_file() else None

    all_results = {}
    csv_rows = []

    # Cache loaded test inputs per (input_mode, selector, budget)
    data_cache = {}
    pool_cache = {}

    for gname, info in sorted(groups.items()):
        imode = info["input_mode"]
        sel = info["selector"]
        budget = info["budget"]
        dkey = (imode, sel, budget)
        if dkey not in data_cache:
            data_cache[dkey] = load_ext_split("test", imode, sel, budget, device)
        x_clean, m_clean, y_t = data_cache[dkey]
        labels = y_t.cpu().numpy()

        # Pool for controlled cutting-plane occlusion (for fixed budget <= 256)
        can_occ = (sel != "all_valid") and (budget <= 256)
        if can_occ:
            pkey = (imode, sel)
            if pkey not in pool_cache:
                pool_cache[pkey] = load_ext_split("test", imode, sel, 512, device)[0]
            pool_512 = pool_cache[pkey]

        print(f"Stress testing {gname} ({len(info['ckpts'])} checkpoints)...", flush=True)
        models = [_load_ckpt(cp, device)[0] for cp in info["ckpts"]]

        # Clean baseline predictions
        clean_preds = [_predict_batch(m, x_clean, m_clean) for m in models]

        g_res = {
            "n_checkpoints": len(models),
            "input_mode": imode,
            "selector": sel,
            "budget": budget,
            "depth_noise_iso": {},
            "depth_noise_z": {},
            "point_dropout": {},
            "partial_occlusion": {},
            "rotation_so3": {},
            "real_visibility": {},
        }

        # 1. Isotropic & Z-only sensor noise
        for z_only, key_name in [(False, "depth_noise_iso"), (True, "depth_noise_z")]:
            for sig in noise_sigmas:
                xn = _apply_sensor_noise(x_clean, sig, imode, seed=70001, z_only=z_only)
                mas, oas, agrs = [], [], []
                for m, cp in zip(models, clean_preds):
                    pr = _predict_batch(m, xn, m_clean)
                    mt = metrics(pr, labels)
                    mas.append(mt["macro_accuracy"] * 100.0)
                    oas.append(mt["accuracy"] * 100.0)
                    agrs.append(float((pr == cp).mean() * 100.0))
                g_res[key_name][str(sig)] = {
                    "macro_mean_pct": round(float(np.mean(mas)), 2),
                    "macro_sd_pct": round(float(np.std(mas, ddof=1)) if len(mas) > 1 else 0.0, 2),
                    "oa_mean_pct": round(float(np.mean(oas)), 2),
                    "agreement_pct": round(float(np.mean(agrs)), 2),
                }
                csv_rows.append(
                    {
                        "group": gname,
                        "stress": key_name,
                        "level": sig,
                        "macro_mean_pct": g_res[key_name][str(sig)]["macro_mean_pct"],
                        "macro_sd_pct": g_res[key_name][str(sig)]["macro_sd_pct"],
                        "oa_mean_pct": g_res[key_name][str(sig)]["oa_mean_pct"],
                        "agreement_pct": g_res[key_name][str(sig)]["agreement_pct"],
                    }
                )

        # 2. Point dropout (for fixed K)
        if m_clean is None:
            for df in drop_fracs:
                xd = _apply_point_dropout(x_clean, df, seed=70002)
                mas, oas, agrs = [], [], []
                for m, cp in zip(models, clean_preds):
                    pr = _predict_batch(m, xd, None)
                    mt = metrics(pr, labels)
                    mas.append(mt["macro_accuracy"] * 100.0)
                    oas.append(mt["accuracy"] * 100.0)
                    agrs.append(float((pr == cp).mean() * 100.0))
                g_res["point_dropout"][str(df)] = {
                    "macro_mean_pct": round(float(np.mean(mas)), 2),
                    "macro_sd_pct": round(float(np.std(mas, ddof=1)) if len(mas) > 1 else 0.0, 2),
                    "oa_mean_pct": round(float(np.mean(oas)), 2),
                    "agreement_pct": round(float(np.mean(agrs)), 2),
                }
                csv_rows.append(
                    {
                        "group": gname,
                        "stress": "point_dropout",
                        "level": df,
                        "macro_mean_pct": g_res["point_dropout"][str(df)]["macro_mean_pct"],
                        "macro_sd_pct": g_res["point_dropout"][str(df)]["macro_sd_pct"],
                        "oa_mean_pct": g_res["point_dropout"][str(df)]["oa_mean_pct"],
                        "agreement_pct": g_res["point_dropout"][str(df)]["agreement_pct"],
                    }
                )

        # 3. Controlled partial occlusion (half-space cutting plane)
        if can_occ:
            for of in occ_fracs:
                xo = _build_occluded_clouds(pool_512, budget, of, imode, seed=70003)
                mas, oas, agrs = [], [], []
                for m, cp in zip(models, clean_preds):
                    pr = _predict_batch(m, xo, None)
                    mt = metrics(pr, labels)
                    mas.append(mt["macro_accuracy"] * 100.0)
                    oas.append(mt["accuracy"] * 100.0)
                    agrs.append(float((pr == cp).mean() * 100.0))
                g_res["partial_occlusion"][str(of)] = {
                    "macro_mean_pct": round(float(np.mean(mas)), 2),
                    "macro_sd_pct": round(float(np.std(mas, ddof=1)) if len(mas) > 1 else 0.0, 2),
                    "oa_mean_pct": round(float(np.mean(oas)), 2),
                    "agreement_pct": round(float(np.mean(agrs)), 2),
                }
                csv_rows.append(
                    {
                        "group": gname,
                        "stress": "partial_occlusion",
                        "level": of,
                        "macro_mean_pct": g_res["partial_occlusion"][str(of)]["macro_mean_pct"],
                        "macro_sd_pct": g_res["partial_occlusion"][str(of)]["macro_sd_pct"],
                        "oa_mean_pct": g_res["partial_occlusion"][str(of)]["oa_mean_pct"],
                        "agreement_pct": g_res["partial_occlusion"][str(of)]["agreement_pct"],
                    }
                )

        # 4. Exact SO(3) rotation check (for 3D inputs)
        if imode in ("metric_xyz", "scale_free_xyz"):
            rot_m = torch.as_tensor(det_rotation(len(x_clean)), device=device)
            xr = torch.bmm(x_clean, rot_m)
            if m_clean is not None:
                xr = xr.masked_fill(~m_clean[..., None], 0.0)
            mas, agrs = [], []
            for m, cp in zip(models, clean_preds):
                pr = _predict_batch(m, xr, m_clean)
                mas.append(metrics(pr, labels)["macro_accuracy"] * 100.0)
                agrs.append(float((pr == cp).mean() * 100.0))
            g_res["rotation_so3"] = {
                "macro_mean_pct": round(float(np.mean(mas)), 2),
                "agreement_pct": round(float(np.mean(agrs)), 2),
            }

        # 5. Real BOP visib_fract stratification
        if visib is not None:
            bins = [
                ("lt_0.50", visib < 0.50),
                ("0.50_0.75", (visib >= 0.50) & (visib < 0.75)),
                ("0.75_0.90", (visib >= 0.75) & (visib < 0.90)),
                ("ge_0.90", visib >= 0.90),
            ]
            for bname, bmask in bins:
                if bmask.sum() == 0:
                    continue
                oas = [float((cp[bmask] == labels[bmask]).mean() * 100.0) for cp in clean_preds]
                g_res["real_visibility"][bname] = {
                    "n": int(bmask.sum()),
                    "oa_mean_pct": round(float(np.mean(oas)), 2),
                }

        all_results[gname] = g_res
        del models
        torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ext5_stress_tests.json").write_text(json.dumps(all_results, indent=2) + "\n")
    if csv_rows:
        with (args.out_dir / "ext5_stress_tests.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    print(json.dumps({"status": "ok", "groups_tested": len(all_results), "out_dir": str(args.out_dir)}))


if __name__ == "__main__":
    main()
