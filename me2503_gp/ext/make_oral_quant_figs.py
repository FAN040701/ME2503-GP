"""Render Oral-grade quantitative vector PDF and 320-DPI PNG figures for TSG-3D
at exact 1:1 double-column print width (6.75 in) in 100% Times/STIX serif typography
(`TeX Gyre Termes` + `STIXGeneral`, 8.2-10.0 pt printed).

Matches the CVPR / NeurIPS / ICML / ICLR Oral visual craft distilled from DMM:
  - Muted cool slate baselines receding into background
  - Single high-contrast hero royal-teal / emerald focus for TSG-3D (Ours)
  - Gold dashed reference ceilings for heavy dense baselines (DGCNN 512 / DGCNN+Geo)
  - Compact high-signal callout badges and generous whitespace

Outputs under `--out-dir` (`figures/oral/`):
  5. `fig5_ladder_and_density_oral.{pdf,png}`
  6. `fig6_cost_and_robustness_oral.{pdf,png}`
  7. `fig7_disambiguation_and_selectors_oral.{pdf,png}`
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from me2503_gp.config import PROJECT

NAVY = "#0B3C5D"
ROYAL = "#0B5E6F"
TEAL = "#0B6E69"
EMERALD = "#0E6251"
MINT_BG = "#E8F7F4"
GOLD = "#B7860B"
GOLD_BG = "#FEF9E7"
AMBER = "#B95808"
CRIMSON = "#9E2A2B"
CORAL = "#C0392B"
PURPLE = "#6C5B7B"
SLATE_DARK = "#1E293B"
SLATE_MID = "#475569"
SLATE_LIGHT = "#94A3B8"
SLATE_PALE = "#CBD5E1"


def _configure_oral_serif() -> None:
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
            "font.size": 9.0,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 7.6,
            "axes.linewidth": 0.9,
            "axes.edgecolor": SLATE_DARK,
            "axes.labelcolor": SLATE_DARK,
            "text.color": SLATE_DARK,
            "xtick.color": SLATE_DARK,
            "ytick.color": SLATE_DARK,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.025,
        }
    )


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
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=320)
    plt.close(fig)
    print(f"Saved Oral quant figure: {out_dir / stem}.pdf & .png", flush=True)


# ---------------------------------------------------------------------------
# FIGURE 5: Four-Level Geometric Information Ladder & Density Sufficiency
# ---------------------------------------------------------------------------

def plot_fig5_ladder_and_density(base: dict, ext: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.72), gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.28})

    # === Panel (a): Horizontal Oral Ladder Bars + Gold Dashed Heavy Ceiling ===
    classical = _load_json(PROJECT / "results" / "classical_metrics.json")
    size_svm = classical["records"][0]["macro_accuracy"] * 100.0 if classical else 24.82

    rows = [
        ("TSG-3D (Ours, 247K)", base[("tri_ppf_local", "cell_noise", 64)], TEAL, True),
        ("Metric 3D ($P_{64}$ XYZ)", base[("xyz_local", "cell_noise", 64)], "#64748B", False),
        ("Scale-Free 3D ($\\hat{P}_{64}$ Geo)", ext[("tri_ppf_local", "scale_free_xyz", "cc_fps", "cell_noise", 64)], "#788799", False),
        ("Scale-Free 3D ($\\hat{P}_{64}$ XYZ)", ext[("xyz_local", "scale_free_xyz", "cc_fps", "cell_noise", 64)], "#94A3B8", False),
        ("2D Silhouette ($U_{64}^{\\mathrm{norm}}$)", ext[("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 64)], "#AEB9C7", False),
        ("1D Size RBF-SVM", (size_svm, 0.0), "#C5CED8", False),
        ("2D Rays ($U_{64}^{\\mathrm{ang}}$)", ext[("xyz_local", "u_ang", "uv_2dfps", "u_rot2d_noise", 64)], "#D6DDE5", False),
    ]
    dgcnn_geo = base.get(("dgcnn_tri_ppf", "cell_noise", 64))

    y = np.arange(len(rows))
    means = [r[1][0] for r in rows]
    sds = [r[1][1] for r in rows]
    cols = [r[2] for r in rows]

    # Subtle gold ceiling zone for 7.3x heavier DGCNN+Geo
    if dgcnn_geo is not None:
        ax1.axvspan(dgcnn_geo[0], 89, color=GOLD_BG, alpha=0.85, zorder=0)
        ax1.axvline(dgcnn_geo[0], color=GOLD, ls="--", lw=1.45, zorder=3,
                    label=f"DGCNN+Geo 1.81M ({dgcnn_geo[0]:.1f}%)")

    ax1.barh(y, means, xerr=sds, height=0.64, color=cols, edgecolor=SLATE_DARK, linewidth=0.6, capsize=2.0, zorder=4)
    for i, (lbl, (mv, sv), _, is_ours) in enumerate(rows):
        ax1.text(mv + sv + 1.1, i, f"{mv:.1f}%", va="center", ha="left", fontsize=7.8,
                 fontweight="bold" if is_ours else "normal",
                 color=EMERALD if is_ours else SLATE_DARK, zorder=6)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.get_yticklabels()[0].set_color(EMERALD)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 95)
    ax1.set_xlabel("Test Macro Accuracy (%)")
    ax1.set_title("(a) Geometric Ladder ($K = 64$)", pad=6)
    ax1.grid(axis="x", linestyle=":", zorder=1)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=SLATE_PALE, fontsize=7.0, handlelength=1.4)

    # Compact gain badge tucked cleanly in open space alongside short bottom bars (zero overlap!)
    ax1.text(
        0.97, 0.29,
        "+16.0 pp Depth\n+11.9 pp Metric\n+5.9 pp 9D Geo",
        transform=ax1.transAxes, ha="right", va="center", fontsize=7.1, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=MINT_BG, edgecolor=EMERALD, lw=0.8),
        zorder=7,
    )

    # === Panel (b): Point Budget Sufficiency Curve (K = 16 .. 2048) ===
    def _collect(pairs):
        xs, ms, ss = [], [], []
        for k, v in pairs:
            if v is not None:
                xs.append(k)
                ms.append(v[0])
                ss.append(v[1])
        return xs, ms, ss

    # Shaded sweet-spot vertical band at K=64
    ax2.axvspan(48, 86, color=MINT_BG, alpha=0.90, zorder=0)
    ax2.axvline(64, color=EMERALD, ls="--", lw=1.1, zorder=2)

    dg512 = ext.get(("dgcnn_xyz", "metric_xyz", "cc_fps", "noise", 512))
    if dg512 is not None:
        ax2.axhline(dg512[0], color=GOLD, ls="--", lw=1.35, zorder=2)

    curves = [
        (
            "TSG-3D Geo (Ours)", TEAL, "o-", 2.1, 4.8,
            [
                (16, ext.get(("tri_ppf_local", "metric_xyz", "cc_fps", "cell_noise", 16))),
                (32, base.get(("tri_ppf_local", "cell_noise", 32))),
                (64, base.get(("tri_ppf_local", "cell_noise", 64))),
                (128, base.get(("tri_ppf_local", "cell_noise", 128))),
                (512, ext.get(("tri_ppf_local", "metric_xyz", "cc_fps", "noise", 512))),
                (2048, ext.get(("tri_ppf_local", "metric_xyz", "all_valid", "noise", 2048))),
            ],
        ),
        (
            "DGCNN XYZ (1.81M)", GOLD, "D--", 1.5, 4.0,
            [
                (64, base.get(("dgcnn_xyz", "noise", 64))),
                (128, base.get(("dgcnn_xyz", "noise", 128))),
                (512, dg512),
            ],
        ),
        (
            "Compact XYZ (247K)", SLATE_MID, "s-.", 1.35, 3.8,
            [
                (16, ext.get(("xyz_local", "metric_xyz", "cc_fps", "cell_noise", 16))),
                (32, base.get(("xyz_local", "cell_noise", 32))),
                (64, base.get(("xyz_local", "cell_noise", 64))),
                (128, base.get(("xyz_local", "cell_noise", 128))),
                (512, ext.get(("xyz_local", "metric_xyz", "cc_fps", "noise", 512))),
            ],
        ),
        (
            "2D Silhouette ($U_b$)", SLATE_LIGHT, "^:", 1.25, 3.6,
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
                         markeredgecolor="#FFFFFF" if col == TEAL else col, markeredgewidth=0.6, label=lbl, zorder=5)

    ax2.annotate(
        "Peak K=64 (384 B)\n+2.3 pp > DGCNN-512",
        xy=(64, 76.99), xytext=(155, 79.5),
        fontsize=7.3, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=MINT_BG, edgecolor=EMERALD, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([16, 32, 64, 128, 512])
    ax2.set_xticklabels(["16", "32", "64", "128", "512"])
    ax2.set_xlim(12, 720)
    ax2.set_ylim(23, 87)
    ax2.set_xlabel("Point Budget $K$ (log$_2$)")
    ax2.set_ylabel("Test Macro Accuracy (%)")
    ax2.set_title("(b) Density Sufficiency Curve", pad=6)
    ax2.grid(True, linestyle=":", zorder=1)
    ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.96, edgecolor=SLATE_PALE,
               fontsize=6.4, handlelength=1.2, columnspacing=0.6)

    _save_dual(fig, out_dir, "fig5_ladder_and_density_oral")


# ---------------------------------------------------------------------------
# FIGURE 6: Cost-Accuracy Pareto, Normal-SNR Breakdown & Visibility Cliff
# ---------------------------------------------------------------------------

def plot_fig6_cost_and_robustness(base: dict, ext: dict, cost: dict, stress: dict, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.75, 2.60), gridspec_kw={"width_ratios": [1.08, 1.12, 0.88], "wspace": 0.34}
    )

    # === Panel (a): GPU Inference Cost vs Accuracy Pareto ===
    l_map = {(r["model"], r["budget"]): r for r in cost.get("models_l_cls", [])}
    pts_pareto = [
        ("TSG-3D 64 ($\\star$)", ("tri_ppf_local", 64), base[("tri_ppf_local", "cell_noise", 64)][0], TEAL, "*", 115, (-20, 8)),
        ("TSG-3D 32", ("tri_ppf_local", 32), base[("tri_ppf_local", "cell_noise", 32)][0], "#38A394", "o", 42, (6, -5)),
        ("TSG-3D 512", ("tri_ppf_local", 512), ext[("tri_ppf_local", "metric_xyz", "cc_fps", "noise", 512)][0], SLATE_MID, "o", 38, (-28, -14)),
        ("DGCNN 512", ("dgcnn_xyz", 512), ext[("dgcnn_xyz", "metric_xyz", "cc_fps", "noise", 512)][0], GOLD, "D", 44, (-16, 8)),
        ("DGCNN+Geo 64", ("dgcnn_tri_ppf", 64), base[("dgcnn_tri_ppf", "cell_noise", 64)][0], AMBER, "D", 44, (7, 3)),
        ("PointNet++ 64", ("pointnet2_knn", 64), base[("pointnet2_knn", "noise", 64)][0], SLATE_LIGHT, "^", 42, (6, -4)),
        ("PointNet 64", ("pointnet_full", 64), base[("pointnet_full", "noise", 64)][0], "#94A3B8", "v", 42, (6, -3)),
    ]
    # Shaded top-left optimal zone
    ax1.axvspan(0.009, 0.038, ymin=0.60, ymax=1.0, color=MINT_BG, alpha=0.80, zorder=0)
    for lbl, mkey, acc_v, col, mk, sz, (dx, dy) in pts_pareto:
        rec = l_map.get(mkey)
        if not rec:
            continue
        x_ms = float(rec["b64_per_inst_ms"])
        ax1.scatter([x_ms], [acc_v], s=sz, c=col, marker=mk, edgecolors=SLATE_DARK, linewidths=0.7, zorder=6)
        ax1.annotate(
            lbl, xy=(x_ms, acc_v), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, fontweight="bold" if "\\star" in lbl else "normal",
            color=EMERALD if "\\star" in lbl else SLATE_DARK, zorder=7,
        )
    ax1.set_xscale("log")
    ax1.set_xlim(0.009, 2.8)
    ax1.set_ylim(58, 83.5)
    ax1.set_xlabel("Batch GPU Latency (ms/inst)")
    ax1.set_ylabel("Test Macro (%)")
    ax1.set_title("(a) Inference Pareto", pad=6)
    ax1.grid(True, linestyle=":", zorder=1)

    # === Panel (b): Isotropic Depth Noise & Normal-SNR Collapse ===
    specs_n = [
        ("TSG-3D $K{=}64$ ($\\star$)", "tri_ppf_local__metric_xyz__cc_fps__k64", TEAL, "o-", 2.1, 4.4),
        ("DGCNN $K{=}512$", "dgcnn_xyz__metric_xyz__cc_fps__noise__k512", GOLD, "D--", 1.5, 3.8),
        ("Geo $K{=}128$ ($k_n{=}24$)", "tri_ppf_large_local__metric_xyz__cc_fps__cell_noise__k128", SLATE_MID, "s-.", 1.35, 3.6),
        ("Geo $K{=}512$ ($k_n{=}12$)", "tri_ppf_local__metric_xyz__cc_fps__noise__k512", CRIMSON, "^-", 1.65, 4.0),
        ("2D $U_{64}$ (Depth-Blind)", "xyz_local__u_norm__uv_2dfps__u_rot2d_noise__k64", SLATE_DARK, "--", 1.25, 0.0),
    ]
    for lbl, gk, col, fmt, lw, ms in specs_n:
        g = stress.get(gk)
        if not g:
            continue
        dn = g["depth_noise_iso"]
        xs = sorted(float(k) for k in dn.keys() if float(k) <= 10.0)
        ys = [dn[str(x)]["macro_mean_pct"] for x in xs]
        ax2.plot(xs, ys, fmt, color=col, lw=lw, markersize=ms, label=lbl, zorder=5 if col == TEAL else 4)

    # Annotate exact +18.1 pp gap at sigma=2mm cleanly in open lower-left white space!
    ax2.annotate(
        "", xy=(2.0, 65.44), xytext=(2.0, 47.32),
        arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.25), zorder=7,
    )
    ax2.annotate(
        "+18.1 pp\n@ 2 mm",
        xy=(2.0, 47.0), xytext=(0.15, 21.0),
        fontsize=6.8, fontweight="bold", color=CRIMSON, va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FDEDEC", edgecolor=CRIMSON, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.95, connectionstyle="arc3,rad=-0.15"),
        zorder=8,
    )
    ax2.set_xlim(-0.3, 10.4)
    ax2.set_ylim(5, 83)
    ax2.set_xticks([0, 2, 5, 10])
    ax2.set_xlabel("Isotropic Noise $\\sigma$ (mm)")
    ax2.set_ylabel("Test Macro (%)")
    ax2.set_title("(b) Normal-SNR Collapse", pad=6)
    ax2.grid(True, linestyle=":", zorder=1)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=SLATE_PALE, fontsize=6.2, handlelength=1.3)

    # === Panel (c): Real BOP Visibility Cliff ===
    vis_d = stress["tri_ppf_local__metric_xyz__cc_fps__k64"]["real_visibility"]
    vbins = [("<0.5", "lt_0.50", CRIMSON), ("0.5–.75", "0.50_0.75", AMBER), (".75–.9", "0.75_0.90", "#5C8EB2"), ("≥0.9", "ge_0.90", TEAL)]
    vx = np.arange(len(vbins))
    vy = [vis_d[k]["oa_mean_pct"] for _, k, _ in vbins]
    vc = [c for _, _, c in vbins]
    ax3.bar(vx, vy, width=0.60, color=vc, edgecolor=SLATE_DARK, linewidth=0.65, zorder=4)
    for i, val in enumerate(vy):
        ax3.text(i, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold",
                 color=EMERALD if i == 3 else (CRIMSON if i == 0 else SLATE_DARK))
    ax3.set_xticks(vx)
    ax3.set_xticklabels([b[0] for b in vbins], fontsize=7.5)
    ax3.set_ylim(0, 106)
    ax3.set_xlabel("Real Visibility Fraction")
    ax3.set_ylabel("Instance OA (%)")
    ax3.set_title("(c) Occlusion Cliff", pad=6)
    ax3.grid(axis="y", linestyle=":", zorder=1)

    _save_dual(fig, out_dir, "fig6_cost_and_robustness_oral")


# ---------------------------------------------------------------------------
# FIGURE 7: 30-CAD Disambiguation (CGES), Selector Trap & Per-Class Gains
# ---------------------------------------------------------------------------

def plot_fig7_disambiguation_and_selectors(base: dict, ext: dict, audit: dict, ext0: dict, out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.75, 2.62), gridspec_kw={"width_ratios": [1.14, 1.00, 0.94], "wspace": 0.34}
    )

    # === Panel (a): Real 30-CAD Complete Disambiguation Rate (tau=5mm) ===
    strats = audit["tless_cad_audit"]["by_tau"]["tau_5.0mm"]["strategies"]
    ks = [4, 8, 16, 32, 64, 128]
    s_order = [
        ("cges_oracle", "CGES Oracle", TEAL, "o-", 2.0, 4.4),
        ("cges_labelfree", "CGES Label-Free ($\\star$)", EMERALD, "s--", 1.8, 4.2),
        ("cc_fps", "3D-FPS (CC)", "#475569", "D-", 1.4, 3.6),
        ("uv_2dfps", "2D-FPS", AMBER, "^:", 1.35, 3.6),
        ("random", "Random", SLATE_LIGHT, "v--", 1.25, 3.5),
        ("grad_saliency", "Grad Saliency", PURPLE, "x-.", 1.45, 4.2),
    ]
    for sk, lbl, col, fmt, lw, ms in s_order:
        ys = [strats[sk][str(k)]["max_zero_amb_pct"] for k in ks]
        ax1.plot(ks, ys, fmt, color=col, lw=lw, markersize=ms, label=lbl, zorder=6 if "cges" in sk else 4)

    ax1.annotate(
        "k=4: 88.7% vs.\n10.9% Saliency",
        xy=(4, 88.65), xytext=(4.3, 66.0),
        fontsize=6.7, fontweight="bold", color=EMERALD,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=MINT_BG, edgecolor=EMERALD, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.0),
        zorder=8,
    )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=7.5)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Selected Points $k$ ($\\tau{=}5$ mm)")
    ax1.set_ylabel("Zero-Ambiguity (%)")
    ax1.set_title("(a) 30-CAD Disambiguation", pad=6)
    ax1.grid(True, linestyle=":", zorder=1)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor=SLATE_PALE, fontsize=6.4, handlelength=1.4)

    # === Panel (b): Selector Outlier-Trap Ablation (K=64, noise) ===
    sel_specs = [
        ("Rand", ext[("xyz_local", "metric_xyz", "random", "noise", 64)][0], ext[("tri_ppf_local", "metric_xyz", "random", "noise", 64)][0], False),
        ("Raw\nFPS", ext[("xyz_local", "metric_xyz", "raw_fps", "noise", 64)][0], ext[("tri_ppf_local", "metric_xyz", "raw_fps", "noise", 64)][0], True),
        ("SOR+\nFPS", ext[("xyz_local", "metric_xyz", "sor_fps", "noise", 64)][0], ext[("tri_ppf_local", "metric_xyz", "sor_fps", "noise", 64)][0], False),
        ("CC+\nFPS", base[("xyz_local", "noise", 64)][0], base[("tri_ppf_local", "noise", 64)][0], False),
    ]
    xb = np.arange(len(sel_specs))
    w = 0.36
    ax2.bar(xb - w / 2, [s[1] for s in sel_specs], width=w, color=SLATE_LIGHT, edgecolor=SLATE_DARK, lw=0.6, label="XYZ (noise)", zorder=4)
    g_cols = [CRIMSON if s[3] else TEAL for s in sel_specs]
    ax2.bar(xb + w / 2, [s[2] for s in sel_specs], width=w, color=g_cols, edgecolor=SLATE_DARK, lw=0.6, label="9D Geo (noise)", zorder=4)

    # Gold dashed line for +cell_noise peak (76.99%)
    peak_c = base[("tri_ppf_local", "cell_noise", 64)][0]
    ax2.axhline(peak_c, color=GOLD, ls="--", lw=1.2, zorder=3)
    ax2.text(0.02, peak_c + 1.5, f"+Voronoi cell: {peak_c:.1f}%", fontsize=6.8, fontweight="bold", color=GOLD)

    for i, s in enumerate(sel_specs):
        ax2.text(i + w / 2, s[2] + 1.0, f"{s[2]:.1f}", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold", color=CRIMSON if s[3] else EMERALD)
    ax2.annotate(
        "−3.9 pp Trap", xy=(1 + w / 2, 60.5), xytext=(1.05, 69.5), ha="center",
        fontsize=6.6, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FDEDEC", edgecolor=CRIMSON, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.95), zorder=7,
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in sel_specs], fontsize=7.4, linespacing=0.95)
    ax2.set_ylim(25, 86)
    ax2.set_xlabel("Point Selector ($K = 64$)")
    ax2.set_ylabel("Test Macro (%)")
    ax2.set_title("(b) Selector Outlier Trap", pad=6)
    ax2.grid(axis="y", linestyle=":", zorder=1)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor=SLATE_PALE, fontsize=6.6)

    # === Panel (c): Top-8 Per-Class 9D Geometric Gains ===
    rows_c = sorted(ext0.get("per_class", []), key=lambda r: r.get("geom_gain_pp", 0.0), reverse=True)[:8]
    yc = np.arange(len(rows_c))
    gvals = [r["geom_gain_pp"] for r in rows_c]
    clbls = [f"Obj {r['obj_id']:02d}" for r in rows_c]
    bar_c = [TEAL if i < 3 else "#4F8A8B" for i in range(len(rows_c))]
    ax3.barh(yc, gvals, height=0.62, color=bar_c, edgecolor=SLATE_DARK, lw=0.6, zorder=4)
    for i, gv in enumerate(gvals):
        ax3.text(gv + 0.5, i, f"+{gv:.1f}", va="center", ha="left", fontsize=7.2,
                 fontweight="bold" if i < 3 else "normal", color=EMERALD if i < 3 else SLATE_DARK)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(clbls, fontsize=7.6, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(gvals) * 1.28)
    ax3.set_xlabel("9D Geo Gain vs. XYZ (pp)")
    ax3.set_title("(c) Top Per-Class Gains", pad=6)
    ax3.grid(axis="x", linestyle=":", zorder=1)

    _save_dual(fig, out_dir, "fig7_disambiguation_and_selectors_oral")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Oral-grade quantitative serif PDF/PNG figures for TSG-3D.")
    ap.add_argument("--ext-dir", type=Path, default=PROJECT / "results" / "ext")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "figures" / "oral")
    args = ap.parse_args()

    _configure_oral_serif()
    base = _base_summary()
    ext = _ext_summary(args.ext_dir)
    cost = _load_json(args.ext_dir / "stage1" / "ext4_cost" / "ext4_cost_benchmark.json")
    stress = _load_json(args.ext_dir / "stage2" / "ext5_full" / "ext5_stress_tests.json")
    audit = _load_json(args.ext_dir / "stage1" / "ext6_audit" / "ext6_geometric_audit.json")
    ext0 = _load_json(args.ext_dir / "stage2" / "ext0_unified" / "ext0_stats.json")

    plot_fig5_ladder_and_density(base, ext, args.out_dir)
    plot_fig6_cost_and_robustness(base, ext, cost, stress, args.out_dir)
    plot_fig7_disambiguation_and_selectors(base, ext, audit, ext0, args.out_dir)
    print("ALL 3 ORAL QUANTITATIVE FIGURES GENERATED SUCCESSFULLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
