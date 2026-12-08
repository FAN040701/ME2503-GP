"""Render fresh, airy, editorial-minimalist quantitative Oral vector PDF & 320-DPI PNG figures
for TSG-3D at exact 1:1 double-column print width (6.75 in) in TeX Gyre Termes + STIX serif.

Directly inspired by NeurIPS 2024 Best Paper (VAR Fig. 3) and NeurIPS 2025 (1000-Layer SSL RL Fig. 1):
  - Soft whisper-mist axes panel (#F8FAFC) with crisp pure-white gridlines (#FFFFFF)
  - Open top and right spines removed; delicate cool-gray left & bottom spines (#94A3B8)
  - Fresh, luminous Nordic Sky & Mint palette: Ocean-Mint (#0EA5A0), Clear Cerulean (#3B82F6),
    Coral-Peach (#E05A47), Soft Periwinkle (#7B6CF6), Warm Honey-Gold (#E5A424), Glacial Slate (#CBD5E1)
  - Zero harsh black bar outlines or heavy cluttered boxes; clean balanced visual density

Outputs (`figures/oral/`):
  5. `fig5_ladder_and_density_oral.{pdf,png}`
  6. `fig6_cost_and_robustness_oral.{pdf,png}`
  7. `fig7_disambiguation_and_selectors_oral.{pdf,png}`
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from me2503_gp.config import PROJECT

INK = "#233042"
SLATE = "#526277"
SLATE_LIGHT = "#94A3B8"
SLATE_PALE = "#CBD5E1"
CANVAS = "#F6F9FC"

MINT = "#0D9488"
MINT_BRIGHT = "#14B8A6"
MINT_SOFT = "#E6FAF7"
SKY = "#2563EB"
SKY_MID = "#60A5FA"
SKY_LIGHT = "#BFDBFE"
LAV = "#7B6CF6"
PEACH = "#E05A47"
PEACH_SOFT = "#FFF2EF"
HONEY = "#D98A1B"
HONEY_SOFT = "#FFF9E8"


def _configure_editorial_serif() -> None:
    from matplotlib import font_manager

    for fdir in (
        Path("/usr/share/fonts/opentype/texgyretermes"),
        Path("/usr/share/fonts/truetype/texgyretermes"),
        Path("/usr/share/fonts/opentype/urw-base35"),
        Path("/usr/share/fonts/truetype/liberation2"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/opentype/stix"),
        Path("/usr/share/fonts/truetype/stix"),
    ):
        if fdir.is_dir():
            for ext in ("*.otf", "*.ttf"):
                for fp in sorted(fdir.glob(ext)):
                    font_manager.fontManager.addfont(str(fp))

    avail = {f.name for f in font_manager.fontManager.ttflist}
    pref = ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"]
    chosen = [n for n in pref if n in avail] or ["serif"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": chosen,
            "mathtext.fontset": "stix",
            "font.size": 8.9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.2,
            "axes.edgecolor": SLATE_LIGHT,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
        }
    )


def _style_airy_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(CANVAS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=3.0, width=0.75, color="#94A3B8")
    ax.grid(True, axis=grid_axis, color="#FFFFFF", linewidth=1.05, zorder=0)
    ax.set_axisbelow(True)


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _base_summary() -> Dict[Tuple[str, str, int], Tuple[float, float]]:
    out: Dict[Tuple[str, str, int], Tuple[float, float]] = {}
    p = PROJECT / "results" / "summary.csv"
    if p.is_file():
        with p.open() as f:
            for r in csv.DictReader(f):
                out[(r["model"], r["recipe"], int(r["budget"]))] = (float(r["macro_mean_pct"]), float(r["macro_sd_pct"]))
    return out


def _ext_summary(ext_dir: Path) -> Dict[Tuple[str, str, str, str, int], Tuple[float, float]]:
    out: Dict[Tuple[str, str, str, str, int], Tuple[float, float]] = {}
    p = ext_dir / "stage2" / "ext_runs" / "ext_summary.csv"
    if p.is_file():
        with p.open() as f:
            for r in csv.DictReader(f):
                key = (r["model"], r["input_mode"], r["selector"], r["recipe"], int(r["budget"]))
                out[key] = (float(r["macro_mean_pct"]), float(r["macro_sd_pct"]))
    return out


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf", facecolor="#FFFFFF")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=320, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved Editorial Oral quant figure: {out_dir / stem}.pdf & .png", flush=True)


# ---------------------------------------------------------------------------
# FIGURE 5: Geometric Information Ladder & Density Sufficiency (VAR + RL Style)
# ---------------------------------------------------------------------------

def plot_fig5_ladder_and_density(base: dict, ext: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.58), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28})
    _style_airy_axis(ax1, grid_axis="x")
    _style_airy_axis(ax2, grid_axis="both")

    classical = _load_json(PROJECT / "results" / "classical_metrics.json")
    size_svm = classical["records"][0]["macro_accuracy"] * 100.0 if classical else 24.82

    # Fresh glacial-to-sky-to-mint harmonic progression (1000-Layer RL gradient beauty!)
    rows = [
        ("TSG-3D (Ours, 247K)", base[("tri_ppf_local", "cell_noise", 64)], MINT_BRIGHT, True),
        ("Metric 3D ($P_{64}$ XYZ)", base[("xyz_local", "cell_noise", 64)], "#60A5FA", False),
        ("Scale-Free 3D ($\\hat{P}_{64}$ Geo)", ext[("tri_ppf_local", "scale_free_xyz", "cc_fps", "cell_noise", 64)], "#81A9F5", False),
        ("Scale-Free 3D ($\\hat{P}_{64}$ XYZ)", ext[("xyz_local", "scale_free_xyz", "cc_fps", "cell_noise", 64)], "#A5C4F7", False),
        ("2D Silhouette ($U_{64}^{\\mathrm{norm}}$)", ext[("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 64)], "#BBD1EC", False),
        ("1D Size RBF-SVM", (size_svm, 0.0), "#CFDCEB", False),
        ("2D Rays ($U_{64}^{\\mathrm{ang}}$)", ext[("xyz_local", "u_ang", "uv_2dfps", "u_rot2d_noise", 64)], "#DDE6F0", False),
    ]
    dgcnn_geo = base.get(("dgcnn_tri_ppf", "cell_noise", 64))
    y = np.arange(len(rows))
    means = [r[1][0] for r in rows]
    sds = [r[1][1] for r in rows]
    cols = [r[2] for r in rows]

    if dgcnn_geo is not None:
        ax1.axvline(dgcnn_geo[0], color=HONEY, ls="--", lw=1.35, zorder=2,
                    label=f"DGCNN+Geo 1.81M ({dgcnn_geo[0]:.1f}%)")

    ax1.barh(y, means, xerr=sds, height=0.62, color=cols, edgecolor="none",
             error_kw=dict(ecolor=SLATE, elinewidth=0.9, capsize=2.0), zorder=4)
    for i, (_, (mv, sv), _, is_ours) in enumerate(rows):
        if not is_ours and mv >= 68.0:
            # Place inside right lip of long sky-blue bars so the 77.3% orange dashed ceiling stays unbroken!
            ax1.text(mv - 2.0, i, f"{mv:.1f}%", va="center", ha="right", fontsize=7.6,
                     fontweight="bold", color="#FFFFFF", zorder=6)
        elif is_ours:
            ax1.text(max(mv + sv + 1.4, (dgcnn_geo[0] + 1.4 if dgcnn_geo else 0.0)), i, f"{mv:.1f}%",
                     va="center", ha="left", fontsize=7.9, fontweight="bold", color=MINT, zorder=6)
        else:
            ax1.text(mv + sv + 1.2, i, f"{mv:.1f}%", va="center", ha="left", fontsize=7.7,
                     fontweight="normal", color=SLATE, zorder=6)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.get_yticklabels()[0].set_color(MINT)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("Test Macro Accuracy (%)")
    ax1.set_title("(a) Geometric Ladder ($K = 64$)", pad=6)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.95, edgecolor="#E2E8F0", fontsize=6.9, handlelength=1.4)

    ax1.text(
        0.97, 0.30,
        "+16.0 pp Depth\n+11.9 pp Metric\n+5.9 pp 9D Geo",
        transform=ax1.transAxes, ha="right", va="center", fontsize=7.0, fontweight="bold", color=MINT,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=MINT_SOFT, edgecolor="#99F6E4", lw=0.8),
        zorder=7,
    )

    # === Panel (b): Point Budget Sufficiency Curve ===
    def _collect(pairs):
        xs, ms, ss = [], [], []
        for k, v in pairs:
            if v is not None:
                xs.append(k)
                ms.append(v[0])
                ss.append(v[1])
        return xs, ms, ss

    ax2.axvspan(48, 86, color=MINT_SOFT, alpha=0.95, zorder=1)
    ax2.axvline(64, color=MINT_BRIGHT, ls=":", lw=1.1, zorder=2)

    dg512 = ext.get(("dgcnn_xyz", "metric_xyz", "cc_fps", "noise", 512))
    if dg512 is not None:
        ax2.axhline(dg512[0], color=HONEY, ls="--", lw=1.25, zorder=2)

    curves = [
        (
            "TSG-3D Geo (Ours)", MINT_BRIGHT, "o-", 2.2, 5.0,
            [
                (16, ext.get(("tri_ppf_local", "metric_xyz", "cc_fps", "cell_noise", 16))),
                (32, base.get(("tri_ppf_local", "cell_noise", 32))),
                (64, base.get(("tri_ppf_local", "cell_noise", 64))),
                (128, base.get(("tri_ppf_local", "cell_noise", 128))),
                (512, ext.get(("tri_ppf_local", "metric_xyz", "cc_fps", "noise", 512))),
            ],
        ),
        (
            "DGCNN XYZ (1.81M)", HONEY, "D--", 1.5, 4.2,
            [(64, base.get(("dgcnn_xyz", "noise", 64))), (128, base.get(("dgcnn_xyz", "noise", 128))), (512, dg512)],
        ),
        (
            "Compact XYZ (247K)", SKY_MID, "s-.", 1.5, 4.0,
            [
                (16, ext.get(("xyz_local", "metric_xyz", "cc_fps", "cell_noise", 16))),
                (32, base.get(("xyz_local", "cell_noise", 32))),
                (64, base.get(("xyz_local", "cell_noise", 64))),
                (128, base.get(("xyz_local", "cell_noise", 128))),
                (512, ext.get(("xyz_local", "metric_xyz", "cc_fps", "noise", 512))),
            ],
        ),
        (
            "2D Silhouette ($U_b$)", "#94A3B8", "^:", 1.35, 3.8,
            [
                (32, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 32))),
                (64, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 64))),
                (128, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 128))),
                (512, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 512))),
            ],
        ),
    ]
    for lbl, col, fmt, lw, ms, pts in curves:
        xs, ms_v, ss_v = _collect(pts)
        if xs:
            ax2.errorbar(xs, ms_v, yerr=ss_v, fmt=fmt, color=col, lw=lw, markersize=ms, capsize=2.2,
                         markeredgecolor="#FFFFFF", markeredgewidth=0.65, label=lbl, zorder=5)

    ax2.annotate(
        "Peak K=64 (384 B)\n+2.3 pp > DGCNN-512",
        xy=(64, 77.6), xytext=(620, 88.2), ha="right", va="top",
        fontsize=6.9, fontweight="bold", color=MINT,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=MINT_SOFT, edgecolor="#99F6E4", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=MINT_BRIGHT, lw=1.1, connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([16, 32, 64, 128, 512])
    ax2.set_xticklabels(["16", "32", "64", "128", "512"])
    ax2.set_xlim(12, 720)
    ax2.set_ylim(23, 91)
    ax2.set_xlabel("Point Budget $K$ (log$_2$)")
    ax2.set_ylabel("Test Macro Accuracy (%)")
    ax2.set_title("(b) Density Sufficiency Curve", pad=6)
    ax2.legend(loc="lower right", ncol=2, frameon=True, facecolor="#FFFFFF", framealpha=0.96,
               edgecolor="#E2E8F0", fontsize=6.4, handlelength=1.2, columnspacing=0.55)

    _save_dual(fig, out_dir, "fig5_ladder_and_density_oral")


# ---------------------------------------------------------------------------
# FIGURE 6: Inference Pareto, Normal-SNR Collapse & Occlusion Cliff
# ---------------------------------------------------------------------------

def plot_fig6_cost_and_robustness(base: dict, ext: dict, cost: dict, stress: dict, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.75, 2.50), gridspec_kw={"width_ratios": [1.08, 1.12, 0.88], "wspace": 0.34}
    )
    _style_airy_axis(ax1, grid_axis="both")
    _style_airy_axis(ax2, grid_axis="both")
    _style_airy_axis(ax3, grid_axis="y")

    # === Panel (a): Clean VAR-Style Inference Pareto ===
    l_map = {(r["model"], r["budget"]): r for r in cost.get("models_l_cls", [])}
    pts_pareto = [
        ("TSG-3D 64", ("tri_ppf_local", 64), base[("tri_ppf_local", "cell_noise", 64)][0], MINT_BRIGHT, "*", 135, (-18, 9)),
        ("TSG-3D 32", ("tri_ppf_local", 32), base[("tri_ppf_local", "cell_noise", 32)][0], "#5EEAD4", "o", 46, (6, -4)),
        ("TSG-3D 512", ("tri_ppf_local", 512), ext[("tri_ppf_local", "metric_xyz", "cc_fps", "noise", 512)][0], "#94A3B8", "o", 42, (-26, -15)),
        ("DGCNN 512", ("dgcnn_xyz", 512), ext[("dgcnn_xyz", "metric_xyz", "cc_fps", "noise", 512)][0], HONEY, "D", 44, (7, 1)),
        ("DGCNN+Geo 64", ("dgcnn_tri_ppf", 64), base[("dgcnn_tri_ppf", "cell_noise", 64)][0], PEACH, "D", 44, (7, 3)),
        ("PointNet++ 64", ("pointnet2_knn", 64), base[("pointnet2_knn", "noise", 64)][0], SKY_MID, "^", 44, (6, -4)),
        ("PointNet 64", ("pointnet_full", 64), base[("pointnet_full", "noise", 64)][0], "#CBD5E1", "v", 44, (6, -3)),
    ]
    ax1.axvspan(0.009, 0.038, ymin=0.60, ymax=1.0, color=MINT_SOFT, alpha=0.90, zorder=1)
    for lbl, mkey, acc_v, col, mk, sz, (dx, dy) in pts_pareto:
        rec = l_map.get(mkey)
        if not rec:
            continue
        x_ms = float(rec["b64_per_inst_ms"])
        ax1.scatter([x_ms], [acc_v], s=sz, c=col, marker=mk, edgecolors="#FFFFFF" if mk != "*" else MINT,
                    linewidths=0.75, zorder=6)
        is_hero = lbl == "TSG-3D 64"
        ax1.annotate(
            lbl, xy=(x_ms, acc_v), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.6, fontweight="bold" if is_hero else "normal",
            color=MINT if is_hero else SLATE, zorder=7,
        )
    ax1.set_xscale("log")
    ax1.set_xlim(0.009, 2.8)
    ax1.set_ylim(58, 83.5)
    ax1.set_xlabel("Batch GPU Latency (ms/inst)")
    ax1.set_ylabel("Test Macro (%)")
    ax1.set_title("(a) Inference Pareto", pad=6)

    # === Panel (b): Normal-SNR Collapse ===
    specs_n = [
        ("TSG-3D $K{=}64$ (Ours)", "tri_ppf_local__metric_xyz__cc_fps__k64", MINT_BRIGHT, "o-", 2.2, 4.6),
        ("DGCNN $K{=}512$", "dgcnn_xyz__metric_xyz__cc_fps__noise__k512", HONEY, "D--", 1.5, 4.0),
        ("Geo $K{=}128$ ($k_n{=}24$)", "tri_ppf_large_local__metric_xyz__cc_fps__cell_noise__k128", SKY_MID, "s-.", 1.4, 3.8),
        ("Geo $K{=}512$ ($k_n{=}12$)", "tri_ppf_local__metric_xyz__cc_fps__noise__k512", PEACH, "^-", 1.8, 4.2),
        ("2D $U_{64}$ (Depth-Blind)", "xyz_local__u_norm__uv_2dfps__u_rot2d_noise__k64", SLATE, "--", 1.2, 0.0),
    ]
    for lbl, gk, col, fmt, lw, ms in specs_n:
        g = stress.get(gk)
        if not g:
            continue
        dn = g["depth_noise_iso"]
        xs = sorted(float(k) for k in dn.keys() if float(k) <= 10.0)
        ys = [dn[str(x)]["macro_mean_pct"] for x in xs]
        ax2.plot(xs, ys, fmt, color=col, lw=lw, markersize=ms, markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                 label=lbl, zorder=5 if col == MINT_BRIGHT else 4)

    ax2.annotate("", xy=(2.0, 65.44), xytext=(2.0, 47.32),
                 arrowprops=dict(arrowstyle="<->", color=PEACH, lw=1.3), zorder=7)
    ax2.annotate(
        "+18.1 pp\n@ 2 mm",
        xy=(1.92, 56.4), xytext=(0.15, 22.0),
        fontsize=6.8, fontweight="bold", color=PEACH, va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PEACH_SOFT, edgecolor="#FBB19F", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=PEACH, lw=1.0, connectionstyle="arc3,rad=-0.16"),
        zorder=8,
    )
    ax2.set_xlim(-0.3, 10.4)
    ax2.set_ylim(5, 83)
    ax2.set_xticks([0, 2, 5, 10])
    ax2.set_xlabel("Isotropic Noise $\\sigma$ (mm)")
    ax2.set_ylabel("Test Macro (%)")
    ax2.set_title("(b) Normal-SNR Collapse", pad=6)
    ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", framealpha=0.96, edgecolor="#E2E8F0", fontsize=6.2, handlelength=1.3)

    # === Panel (c): Fresh Pastel Gradient Occlusion Cliff ===
    vis_d = stress["tri_ppf_local__metric_xyz__cc_fps__k64"]["real_visibility"]
    vbins = [("<0.5", "lt_0.50", PEACH), ("0.5–.75", "0.50_0.75", "#F5B73B"), (".75–.9", "0.75_0.90", SKY_MID), ("≥0.9", "ge_0.90", MINT_BRIGHT)]
    vx = np.arange(len(vbins))
    vy = [vis_d[k]["oa_mean_pct"] for _, k, _ in vbins]
    vc = [c for _, _, c in vbins]
    ax3.bar(vx, vy, width=0.58, color=vc, edgecolor="none", zorder=4)
    for i, val in enumerate(vy):
        ax3.text(i, val + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold",
                 color=MINT if i == 3 else (PEACH if i == 0 else SLATE))
    ax3.set_xticks(vx)
    ax3.set_xticklabels([b[0] for b in vbins], fontsize=7.5)
    ax3.set_ylim(0, 106)
    ax3.set_xlabel("Real Visibility Fraction")
    ax3.set_ylabel("Instance OA (%)")
    ax3.set_title("(c) Occlusion Cliff", pad=6)

    _save_dual(fig, out_dir, "fig6_cost_and_robustness_oral")


# ---------------------------------------------------------------------------
# FIGURE 7: 30-CAD Disambiguation (CGES), Selector Trap & Per-Class Gains
# ---------------------------------------------------------------------------

def plot_fig7_disambiguation_and_selectors(base: dict, ext: dict, audit: dict, ext0: dict, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.75, 2.54), gridspec_kw={"width_ratios": [1.14, 1.00, 0.94], "wspace": 0.34}
    )
    _style_airy_axis(ax1, grid_axis="both")
    _style_airy_axis(ax2, grid_axis="y")
    _style_airy_axis(ax3, grid_axis="x")

    # === Panel (a): Real 30-CAD Complete Disambiguation ===
    strats = audit["tless_cad_audit"]["by_tau"]["tau_5.0mm"]["strategies"]
    ks = [4, 8, 16, 32, 64, 128]
    s_order = [
        ("cges_oracle", "CGES Oracle", MINT, "o-", 2.1, 4.6),
        ("cges_labelfree", "CGES Label-Free", MINT_BRIGHT, "s--", 1.85, 4.2),
        ("cc_fps", "3D-FPS (CC)", SKY_MID, "D-", 1.45, 3.8),
        ("uv_2dfps", "2D-FPS", HONEY, "^:", 1.4, 3.8),
        ("random", "Random", "#94A3B8", "v--", 1.3, 3.6),
        ("grad_saliency", "Grad Saliency", LAV, "x-.", 1.5, 4.4),
    ]
    for sk, lbl, col, fmt, lw, ms in s_order:
        ys = [strats[sk][str(k)]["max_zero_amb_pct"] for k in ks]
        ax1.plot(ks, ys, fmt, color=col, lw=lw, markersize=ms, markeredgecolor="#FFFFFF" if "x" not in fmt else col,
                 markeredgewidth=0.5, label=lbl, zorder=6 if "cges" in sk else 4)

    ax1.annotate(
        "k=4: 88.7%\nvs. 10.9% Sal.",
        xy=(4.08, 88.4), xytext=(4.3, 79.5), ha="left", va="center",
        fontsize=6.5, fontweight="bold", color=MINT,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=MINT_SOFT, edgecolor="#99F6E4", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=MINT_BRIGHT, lw=1.0),
        zorder=8,
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=7.5)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Selected Points $k$ ($\\tau{=}5$ mm)")
    ax1.set_ylabel("Zero-Ambiguity (%)")
    ax1.set_title("(a) 30-CAD Disambiguation", pad=6)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.96, edgecolor="#E2E8F0", fontsize=6.4, handlelength=1.4)

    # === Panel (b): Selector Outlier Trap ===
    sel_specs = [
        ("Rand", ext[("xyz_local", "metric_xyz", "random", "noise", 64)][0], ext[("tri_ppf_local", "metric_xyz", "random", "noise", 64)][0], False),
        ("Raw\nFPS", ext[("xyz_local", "metric_xyz", "raw_fps", "noise", 64)][0], ext[("tri_ppf_local", "metric_xyz", "raw_fps", "noise", 64)][0], True),
        ("SOR+\nFPS", ext[("xyz_local", "metric_xyz", "sor_fps", "noise", 64)][0], ext[("tri_ppf_local", "metric_xyz", "sor_fps", "noise", 64)][0], False),
        ("CC+\nFPS", base[("xyz_local", "noise", 64)][0], base[("tri_ppf_local", "noise", 64)][0], False),
    ]
    xb = np.arange(len(sel_specs))
    w = 0.36
    ax2.bar(xb - w / 2, [s[1] for s in sel_specs], width=w, color="#CBD5E1", edgecolor="none", label="XYZ (noise)", zorder=4)
    g_cols = [PEACH if s[3] else MINT_BRIGHT for s in sel_specs]
    ax2.bar(xb + w / 2, [s[2] for s in sel_specs], width=w, color=g_cols, edgecolor="none", label="9D Geo (noise)", zorder=4)

    peak_c = base[("tri_ppf_local", "cell_noise", 64)][0]
    ax2.axhline(peak_c, color=HONEY, ls="--", lw=1.2, zorder=3)
    ax2.text(0.02, peak_c + 1.5, f"+Voronoi cell: {peak_c:.1f}%", fontsize=6.8, fontweight="bold", color=HONEY)

    for i, s in enumerate(sel_specs):
        kw_bbox = dict(boxstyle="square,pad=0.06", facecolor=CANVAS, edgecolor="none") if i == 3 else None
        ax2.text(i + w / 2, s[2] + 0.9, f"{s[2]:.1f}", ha="center", va="bottom", fontsize=6.8,
                 fontweight="bold", color=PEACH if s[3] else MINT, bbox=kw_bbox, zorder=6)
    ax2.annotate(
        "−3.9 pp Trap", xy=(1 + w / 2, 61.2), xytext=(1.08, 70.0), ha="center",
        fontsize=6.6, fontweight="bold", color=PEACH,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PEACH_SOFT, edgecolor="#FBB19F", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=PEACH, lw=0.95), zorder=7,
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in sel_specs], fontsize=7.4, linespacing=0.95)
    ax2.set_ylim(25, 86)
    ax2.set_xlabel("Point Selector ($K = 64$)")
    ax2.set_ylabel("Test Macro (%)")
    ax2.set_title("(b) Selector Outlier Trap", pad=6)
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.96, edgecolor="#E2E8F0", fontsize=6.5)

    # === Panel (c): Fresh Mint-to-Sky Gradient Top-8 Per-Class Gains ===
    rows_c = sorted(ext0.get("per_class", []), key=lambda r: r.get("geom_gain_pp", 0.0), reverse=True)[:8]
    yc = np.arange(len(rows_c))
    gvals = [r["geom_gain_pp"] for r in rows_c]
    clbls = [f"Obj {r['obj_id']:02d}" for r in rows_c]
    # Smooth gradient from luminous ocean-mint down to fresh sky-blue
    grad_cols = ["#0EA5A0", "#14B8A6", "#2DD4BF", "#38BDF8", "#60A5FA", "#7DD3FC", "#93C5FD", "#A5C4F7"]
    ax3.barh(yc, gvals, height=0.60, color=grad_cols[: len(rows_c)], edgecolor="none", zorder=4)
    for i, gv in enumerate(gvals):
        ax3.text(gv + 0.5, i, f"+{gv:.1f}", va="center", ha="left", fontsize=7.2,
                 fontweight="bold" if i < 3 else "normal", color=MINT if i < 3 else SLATE)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(clbls, fontsize=7.6, fontweight="bold", color=INK)
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(gvals) * 1.36)
    ax3.set_xlabel("9D Geo Gain vs. XYZ (pp)")
    ax3.set_title("(c) Top Per-Class Gains", pad=6)

    _save_dual(fig, out_dir, "fig7_disambiguation_and_selectors_oral")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render fresh editorial Oral quantitative serif figures.")
    ap.add_argument("--ext-dir", type=Path, default=PROJECT / "results" / "ext")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "figures" / "oral")
    args = ap.parse_args()

    _configure_editorial_serif()
    base = _base_summary()
    ext = _ext_summary(args.ext_dir)
    cost = _load_json(args.ext_dir / "stage1" / "ext4_cost" / "ext4_cost_benchmark.json")
    stress = _load_json(args.ext_dir / "stage2" / "ext5_full" / "ext5_stress_tests.json")
    audit = _load_json(args.ext_dir / "stage1" / "ext6_audit" / "ext6_geometric_audit.json")
    ext0 = _load_json(args.ext_dir / "stage2" / "ext0_unified" / "ext0_stats.json")

    plot_fig5_ladder_and_density(base, ext, args.out_dir)
    plot_fig6_cost_and_robustness(base, ext, cost, stress, args.out_dir)
    plot_fig7_disambiguation_and_selectors(base, ext, audit, ext0, args.out_dir)
    print("ALL 3 EDITORIAL ORAL V2 QUANTITATIVE FIGURES GENERATED SUCCESSFULLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
