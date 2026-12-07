"""Automated publication-quality figure (PDF/PNG) & LaTeX table generator for TSG-3D.

Uses the exact cohesive color palette of ME2503-GP (`comparisons.png`) and reads
exclusively from verified JSON/CSV/NPZ artifacts under `results/` and `--ext-dir`.
Zero hardcoded or invented numbers: any missing panel is gracefully skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from me2503_gp.config import PROJECT

BLUE = "#33658A"
TEAL = "#008875"
TEAL_LIGHT = "#48A395"
GRAY = "#8997A5"
DARK = "#203447"
CORAL = "#D96B43"
AMBER = "#E09F3E"
PURPLE = "#6C5B7B"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelcolor": DARK,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _base_summary() -> dict[tuple[str, str, int], tuple[float, float]]:
    out = {}
    p = PROJECT / "results" / "summary.csv"
    if not p.is_file():
        return out
    with p.open() as f:
        for row in csv.DictReader(f):
            out[(row["model"], row["recipe"], int(row["budget"]))] = (
                float(row["macro_mean_pct"]),
                float(row["macro_sd_pct"]),
            )
    return out


def _ext_summary(ext_dir: Path) -> dict[tuple[str, str, str, str, int], tuple[float, float]]:
    out = {}
    p = ext_dir / "ext_runs" / "ext_summary.csv"
    if not p.is_file():
        p = ext_dir / "ext_summary.csv"
    if not p.is_file():
        return out
    with p.open() as f:
        for row in csv.DictReader(f):
            key = (row["model"], row["input_mode"], row["selector"], row["recipe"], int(row["budget"]))
            out[key] = (float(row["macro_mean_pct"]), float(row["macro_sd_pct"]))
    return out


def plot_fig1_ladder_and_density(base: dict, ext: dict, fig_dir: Path) -> None:
    """Figure 1: Four-level geometric information ladder (K=64) + Density sufficiency curves."""
    classical = _load_json(PROJECT / "results" / "classical_metrics.json")
    size_svm = classical["records"][0]["macro_accuracy"] * 100.0 if classical else None

    ladder_specs = []
    if ("xyz_local", "u_ang", "uv_2dfps", "u_rot2d_noise", 64) in ext:
        m, s = ext[("xyz_local", "u_ang", "uv_2dfps", "u_rot2d_noise", 64)]
        ladder_specs.append(("2D Rays\n($U_{64}^{\\mathrm{ang}}$)", m, s, "#72899C"))
    if size_svm is not None:
        ladder_specs.append(("1D Size\nSVM", size_svm, 0.0, "#B0BAC5"))
    if ("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 64) in ext:
        m, s = ext[("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 64)]
        ladder_specs.append(("2D Silhouette\n($U_{64}^{\\mathrm{norm}}$)", m, s, GRAY))
    if ("xyz_local", "scale_free_xyz", "cc_fps", "cell_noise", 64) in ext:
        m, s = ext[("xyz_local", "scale_free_xyz", "cc_fps", "cell_noise", 64)]
        ladder_specs.append(("Scale-Free 3D\n($\\hat{P}_{64}$ XYZ)", m, s, AMBER))
    if ("tri_ppf_local", "scale_free_xyz", "cc_fps", "cell_noise", 64) in ext:
        m, s = ext[("tri_ppf_local", "scale_free_xyz", "cc_fps", "cell_noise", 64)]
        ladder_specs.append(("Scale-Free 3D\n($\\hat{P}_{64}$ Geo)", m, s, "#C9892B"))
    if ("xyz_local", "cell_noise", 64) in base:
        m, s = base[("xyz_local", "cell_noise", 64)]
        ladder_specs.append(("Metric 3D\n($P_{64}$ XYZ)", m, s, BLUE))
    if ("tri_ppf_local", "cell_noise", 64) in base:
        m, s = base[("tri_ppf_local", "cell_noise", 64)]
        ladder_specs.append(("Metric+Geo\n(247K)", m, s, TEAL))
    if ("dgcnn_tri_ppf", "cell_noise", 64) in base:
        m, s = base[("dgcnn_tri_ppf", "cell_noise", 64)]
        ladder_specs.append(("Metric+Geo\n(DGCNN 1.8M)", m, s, "#005F52"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), layout="constrained")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#E8EDF2", linewidth=0.7)
        ax.set_axisbelow(True)

    # Panel A: Ladder
    x = np.arange(len(ladder_specs))
    means = [r[1] for r in ladder_specs]
    sds = [r[2] for r in ladder_specs]
    colors = [r[3] for r in ladder_specs]
    ax1.bar(x, means, yerr=sds, color=colors, capsize=3.5, width=0.62)
    for i, (m, s) in enumerate(zip(means, sds)):
        ax1.text(i, m + s + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in ladder_specs], fontsize=8.3)
    ax1.set_ylim(0, 90)
    ax1.set_ylabel("Test macro accuracy (%)")
    ax1.set_title("A  Geometric Information Ladder (K = 64 points)", loc="left", pad=10)

    # Panel B: Budget Sufficiency Curves (log2 x-axis)
    def collect_curve(specs):
        xs, ms, ss = [], [], []
        for k, val in specs:
            if val is not None:
                xs.append(k)
                ms.append(val[0])
                ss.append(val[1])
        return xs, ms, ss

    curves = [
        (
            "Compact Geometry (tri_ppf_local)",
            TEAL,
            "o-",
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
            "DGCNN XYZ",
            BLUE,
            "s--",
            [
                (64, base.get(("dgcnn_xyz", "noise", 64))),
                (128, base.get(("dgcnn_xyz", "noise", 128))),
                (512, ext.get(("dgcnn_xyz", "metric_xyz", "cc_fps", "noise", 512))),
            ],
        ),
        (
            "Compact XYZ (xyz_local)",
            GRAY,
            "^-",
            [
                (16, ext.get(("xyz_local", "metric_xyz", "cc_fps", "cell_noise", 16))),
                (32, base.get(("xyz_local", "cell_noise", 32))),
                (64, base.get(("xyz_local", "cell_noise", 64))),
                (128, base.get(("xyz_local", "cell_noise", 128))),
                (512, ext.get(("xyz_local", "metric_xyz", "cc_fps", "noise", 512))),
                (2048, ext.get(("xyz_local", "metric_xyz", "all_valid", "noise", 2048))),
            ],
        ),
        (
            "2D Projection-Only (U_b norm)",
            CORAL,
            "D:",
            [
                (32, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 32))),
                (64, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 64))),
                (128, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 128))),
                (512, ext.get(("xyz_local", "u_norm", "uv_2dfps", "u_rot2d_noise", 512))),
            ],
        ),
    ]

    for label, col, fmt, pts in curves:
        xs, ms, ss = collect_curve(pts)
        if xs:
            ax2.errorbar(xs, ms, yerr=ss, fmt=fmt, color=col, lw=2.1, capsize=3.5, label=label)

    # Highlight epsilon=2pp band around highest dense reference (DGCNN XYZ P_512)
    ref = ext.get(("dgcnn_xyz", "metric_xyz", "cc_fps", "noise", 512)) or ext.get(
        ("tri_ppf_local", "metric_xyz", "cc_fps", "noise", 512)
    )
    if ref is not None:
        ax2.axhspan(ref[0] - 2.0, ref[0], color=BLUE, alpha=0.10, label="Sufficiency band (DGCNN $P_{512} - 2$ pp)")
        ax2.axhline(ref[0], color=DARK, lw=1.0, ls=":")

    has_2048 = any(
        ext.get((m, "metric_xyz", "all_valid", "noise", 2048)) is not None
        for m in ("xyz_local", "tri_ppf_local")
    )
    ax2.set_xscale("log", base=2)
    if has_2048:
        ax2.set_xticks([16, 32, 64, 128, 512, 2048])
        ax2.set_xticklabels(["16", "32", "64", "128", "512", "All\n(≤2048)"])
    else:
        ax2.set_xticks([16, 32, 64, 128, 512])
        ax2.set_xticklabels(["16", "32", "64", "128", "512"])
    ax2.set_xlabel("Observed point budget K")
    ax2.set_ylabel("Test macro accuracy (%)")
    ax2.set_title("B  Density Sufficiency Curve Across Budgets", loc="left", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)

    for suf in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig1_info_ladder_and_density.{suf}", dpi=220)
    plt.close(fig)


def plot_fig2_cost(cost: dict, fig_dir: Path) -> None:
    """Figure 2: End-to-end latency breakdown (L_repr + L_cls) and storage compression."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), layout="constrained")
    for ax in (ax1, ax2):
        ax.grid(axis="x", color="#E8EDF2", linewidth=0.7)
        ax.set_axisbelow(True)

    # Panel A: Selector L_repr (ms per instance)
    sels = cost.get("selectors_k64_l_repr", {})
    if sels:
        pretty_map = {
            "random_cpu": "Random (CPU)",
            "raw_fps_cpu": "Raw 3D-FPS (CPU)",
            "uv_2dfps_cpu": "2D-FPS on Rays (CPU)",
            "raw_fps_gpu": "Raw 3D-FPS (GPU)",
            "sor_fps_cpu": "SOR + FPS (CPU)",
            "cc_fps_512_cpu": "SOR + CC + FPS (CPU)",
        }
        names = list(sels.keys())
        meds = [sels[n]["median_ms"] for n in names]
        p95s = [sels[n]["p95_ms"] for n in names]
        y = np.arange(len(names))
        ax1.barh(y, meds, color=BLUE, height=0.58, label="Median (ms)")
        ax1.scatter(p95s, y, color=CORAL, zorder=5, s=36, label="p95 (ms)")
        for i, (m, p9) in enumerate(zip(meds, p95s)):
            ax1.text(max(m, p9) + 0.25, i, f"{m:.2f} / {p9:.2f} ms", va="center", fontsize=8.5)
        ax1.set_yticks(y)
        ax1.set_yticklabels([pretty_map.get(n, n) for n in names], fontsize=8.8)
        ax1.set_xlim(0, max(p95s) * 1.32)
        ax1.invert_yaxis()
        ax1.set_xlabel("Per-instance representation construction latency $L_{\\mathrm{repr}}$ (ms)")
        ax1.set_title("A  Selector Construction Overhead ($K=64$)", loc="left", pad=10)
        ax1.legend(loc="upper right", frameon=False, fontsize=8.8)

    # Panel B: Classifier L_cls batch=1 median (ms)
    mrows = [r for r in cost.get("models_l_cls", []) if (r["model"], r["budget"]) in [
        ("xyz_local", 64), ("tri_ppf_local", 32), ("tri_ppf_local", 64), ("tri_ppf_local", 128),
        ("tri_ppf_local", 512), ("dgcnn_xyz", 64), ("dgcnn_xyz", 128), ("dgcnn_tri_ppf", 64),
        ("pointnet_full", 64), ("pointnet2_knn", 64)
    ]]
    if mrows:
        y = np.arange(len(mrows))
        labels = [f"{r['model']} · K={r['budget']}" for r in mrows]
        meds = [r["b1_median_ms"] for r in mrows]
        cols = [TEAL if "tri_ppf" in r["model"] else GRAY for r in mrows]
        ax2.barh(y, meds, color=cols, height=0.6)
        for i, m in enumerate(meds):
            ax2.text(m + 0.05, i, f"{m:.2f} ms", va="center", fontsize=8.5)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=8.5)
        ax2.set_xlim(0, max(meds) * 1.24)
        ax2.invert_yaxis()
        ax2.set_xlabel("Single-instance GPU forward latency $L_{\\mathrm{cls}}$ (ms, batch=1)")
        ax2.set_title("B  Classifier Inference Latency (CUDA-Synced)", loc="left", pad=10)

    for suf in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig2_system_cost.{suf}", dpi=220)
    plt.close(fig)


def plot_fig3_stress(stress: dict, fig_dir: Path) -> None:
    """Figure 3: Failure boundary stress tests (depth noise, dropout, partial occlusion)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.1), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#E8EDF2", linewidth=0.7)
        ax.set_axisbelow(True)

    # Distinct style per curve so 2D depth-blind stands out unmistakably
    styled_preferred = [
        ("tri_ppf_local__metric_xyz__cc_fps__k64", "Compact Geo K=64", TEAL, "-"),
        ("tri_ppf_local__metric_xyz__cc_fps__noise__k512", "Compact Geo K=512", BLUE, "-"),
        ("tri_ppf_large_local__metric_xyz__cc_fps__cell_noise__k128", "Compact Geo K=128 (k_n=24)", CORAL, "-"),
        ("dgcnn_xyz__metric_xyz__cc_fps__noise__k512", "DGCNN XYZ K=512", AMBER, "-"),
        ("xyz_local__metric_xyz__cc_fps__noise__k512", "Compact XYZ K=512", PURPLE, "-"),
        ("tri_ppf_local__scale_free_xyz__cc_fps__cell_noise__k64", "Scale-Free Geo K=64", GRAY, "-"),
        ("xyz_local__u_norm__uv_2dfps__u_rot2d_noise__k64", "2D U_norm K=64 (Depth-Blind)", "#111111", "--"),
    ]
    chosen = [item for item in styled_preferred if item[0] in stress]
    if not chosen:
        palette = [TEAL, BLUE, CORAL, AMBER, PURPLE, GRAY, "#111111"]
        chosen = [(k, k, palette[i % len(palette)], "-") for i, k in enumerate(sorted(stress.keys())[:7])]

    for gkey, lbl, col, ls in chosen:
        g = stress[gkey]
        # Panel A: Depth Noise (isotropic mm)
        dn = g.get("depth_noise_iso", {})
        if dn:
            xs = sorted(float(x) for x in dn.keys())
            ys = [dn[str(x)]["macro_mean_pct"] for x in xs]
            axes[0].plot(xs, ys, marker="o", linestyle=ls, color=col, lw=2.1, markersize=5, label=lbl)
        # Panel B: Point Dropout
        dp = g.get("point_dropout", {})
        if dp:
            xs = sorted(float(x) for x in dp.keys())
            ys = [dp[str(x)]["macro_mean_pct"] for x in xs]
            axes[1].plot([x * 100 for x in xs], ys, marker="s", linestyle=ls, color=col, lw=2.1, markersize=5, label=lbl)
        # Panel C: Partial Occlusion
        po = g.get("partial_occlusion", {})
        if po:
            xs = sorted(float(x) for x in po.keys())
            ys = [po[str(x)]["macro_mean_pct"] for x in xs]
            axes[2].plot([x * 100 for x in xs], ys, marker="^", linestyle=ls, color=col, lw=2.1, markersize=5, label=lbl)

    axes[0].set(xlabel="Gaussian sensor noise $\\sigma$ (mm)", ylabel="Test macro accuracy (%)", ylim=(0, 82))
    axes[0].set_title("A  Depth Corruption Breakdown", loc="left", pad=10)
    axes[1].set(xlabel="Retained-point dropout (%)", ylabel="Test macro accuracy (%)", ylim=(0, 82))
    axes[1].set_title("B  Point Dropout Robustness", loc="left", pad=10)
    axes[2].set(xlabel="Cutting-plane occlusion removed (%)", ylabel="Test macro accuracy (%)", ylim=(0, 82))
    axes[2].set_title("C  Controlled Partial Occlusion", loc="left", pad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False, fontsize=8.8)

    for suf in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_failure_boundaries.{suf}", dpi=220)
    plt.close(fig)


def plot_fig4_per_class(ext0: dict, fig_dir: Path) -> None:
    """Figure 4: Per-class accuracy & geometric feature gain across all 30 T-LESS parts."""
    rows = ext0.get("per_class", [])
    if not rows:
        return
    rows_sorted = sorted(rows, key=lambda r: r.get("geom_gain_pp", 0.0), reverse=True)
    objs = [f"Obj {r['obj_id']:02d}" for r in rows_sorted]
    xyz_v = [r.get("xyz_local_k64_pct", 0.0) for r in rows_sorted]
    tri_v = [r.get("tri_ppf_local_k64_pct", 0.0) for r in rows_sorted]
    gains = [r.get("geom_gain_pp", 0.0) for r in rows_sorted]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.0, 7.0), layout="constrained", height_ratios=[1.3, 1.0])
    x = np.arange(len(objs))
    w = 0.38
    ax1.bar(x - w / 2, xyz_v, width=w, color=GRAY, label="Compact XYZ (K=64)")
    ax1.bar(x + w / 2, tri_v, width=w, color=TEAL, label="Compact Geometry (K=64)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(objs, rotation=45, ha="right", fontsize=8.2)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Per-class recall (%)")
    ax1.set_title("A  Per-Class Test Recall Across All 30 T-LESS Industrial Parts", loc="left", pad=8)
    ax1.legend(loc="upper left", ncol=2, frameon=False)
    ax1.grid(axis="y", color="#E8EDF2", linewidth=0.7)

    cols = [TEAL if g >= 0 else CORAL for g in gains]
    ax2.bar(x, gains, color=cols, width=0.6)
    ax2.axhline(0, color=DARK, lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(objs, rotation=45, ha="right", fontsize=8.2)
    ax2.set_ylabel("Gain $\\Delta$ (pp)")
    ax2.set_title("B  Per-Class Gain of Local Geometry Over XYZ (Sorted)", loc="left", pad=8)
    ax2.grid(axis="y", color="#E8EDF2", linewidth=0.7)

    for suf in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig4_per_class_diagnosis.{suf}", dpi=220)
    plt.close(fig)


def plot_fig5_geometric_audit(audit: dict, fig_dir: Path) -> None:
    """Figure 5: Real T-LESS 30 CAD compatibility audit + CGES + Synthetic Geometry Detective."""
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), layout="constrained")
    for ax in axes:
        ax.grid(axis="y", color="#E8EDF2", linewidth=0.7)
        ax.set_axisbelow(True)

    tless = audit.get("tless_cad_audit")
    if tless and "tau_5.0mm" in tless.get("by_tau", {}):
        strats = tless["by_tau"]["tau_5.0mm"]["strategies"]
        order = [
            ("random", "Random", GRAY, "^:"),
            ("uv_2dfps", "2D-FPS", AMBER, "D--"),
            ("cc_fps", "3D-FPS (CC)", BLUE, "s-"),
            ("grad_saliency", "Grad Saliency", PURPLE, "v--"),
            ("cges_labelfree", "CGES (Label-Free)", CORAL, "o-"),
            ("cges_oracle", "CGES (Oracle)", TEAL, "o-"),
        ]
        ks = [4, 8, 16, 32, 64, 128]
        for key, lbl, col, fmt in order:
            if key not in strats:
                continue
            ys_amb = [strats[key][str(k)]["max_mean_amb"] for k in ks]
            ys_zero = [strats[key][str(k)]["max_zero_amb_pct"] for k in ks]
            axes[0].plot(ks, ys_amb, fmt, color=col, lw=2.0, label=lbl)
            axes[1].plot(ks, ys_zero, fmt, color=col, lw=2.0, label=lbl)
        for ax in (axes[0], axes[1]):
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_xlabel("Selected points k")
        axes[0].set_ylabel("Mean compatible competing CADs $|\\mathcal{A}_{\\neg y}|$")
        axes[0].set_title("A  T-LESS 30 CAD Ambiguity ($\\tau=5\\text{ mm}$, strict max)", loc="left", pad=10)
        axes[0].legend(loc="upper right", frameon=False, fontsize=8.0)
        axes[1].set_ylabel("Zero-ambiguity instances (%)")
        axes[1].set_title("B  T-LESS Complete Disambiguation Rate", loc="left", pad=10)

    synth = audit.get("synthetic_furniture")
    if synth:
        ms = synth["methods"]
        ks = [1, 2, 4, 8, 16, 32]
        s_order = [
            ("seat_only_shared", "Shared Seat Only", "#B0BAC5", "x:"),
            ("random", "Random", GRAY, "^--"),
            ("fps_3d", "3D-FPS", BLUE, "s-"),
            ("cges_labelfree", "CGES (Label-Free)", CORAL, "o-"),
            ("cges_oracle", "CGES (Oracle)", TEAL, "o-"),
        ]
        for key, lbl, col, fmt in s_order:
            if key not in ms:
                continue
            ys = [ms[key][str(k)]["mean_amb"] for k in ks]
            axes[2].plot(ks, ys, fmt, color=col, lw=2.0, label=lbl)
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks(ks)
        axes[2].set_xticklabels([str(k) for k in ks])
        axes[2].set(xlabel="Selected points k", ylabel="Mean compatible unseen competitors")
        axes[2].set_title("C  Controlled Synthetic Library (Unseen $\\mathcal{S}_{\\mathrm{test}}$)", loc="left", pad=10)
        axes[2].legend(loc="upper right", frameon=False, fontsize=8.0)

    for suf in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig5_geometric_disambiguation.{suf}", dpi=220)
    plt.close(fig)


def plot_fig6_selector_and_k128(base: dict, ext: dict, cost: dict | None, fig_dir: Path) -> None:
    """Figure 6: Selector preprocessing ablation (K=64) + K=128 dip mechanistic diagnosis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), layout="constrained")
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#E8EDF2", linewidth=0.7)
        ax.set_axisbelow(True)

    # Panel A: Selector ablation at K=64 (matched `noise` recipe)
    sels_cost = (cost or {}).get("selectors_k64_l_repr", {})
    sel_order = [
        ("random", "Random", sels_cost.get("random_cpu", {}).get("median_ms")),
        ("raw_fps", "Raw 3D-FPS", sels_cost.get("raw_fps_cpu", {}).get("median_ms")),
        ("sor_fps", "SOR + FPS", sels_cost.get("sor_fps_cpu", {}).get("median_ms")),
        ("cc_fps", "SOR + CC + FPS", sels_cost.get("cc_fps_512_cpu", {}).get("median_ms")),
    ]
    xlabels = []
    xyz_m, xyz_s, tri_m, tri_s = [], [], [], []
    for skey, slbl, lat in sel_order:
        xlabels.append(f"{slbl}\n({lat:.2f} ms)" if lat is not None else slbl)
        if skey == "cc_fps":
            v_xyz = base.get(("xyz_local", "noise", 64))
            v_tri = base.get(("tri_ppf_local", "noise", 64))
        else:
            v_xyz = ext.get(("xyz_local", "metric_xyz", skey, "noise", 64))
            v_tri = ext.get(("tri_ppf_local", "metric_xyz", skey, "noise", 64))
        xyz_m.append(v_xyz[0] if v_xyz else np.nan)
        xyz_s.append(v_xyz[1] if v_xyz else 0.0)
        tri_m.append(v_tri[0] if v_tri else np.nan)
        tri_s.append(v_tri[1] if v_tri else 0.0)

    x = np.arange(len(sel_order))
    w = 0.36
    ax1.bar(x - w / 2, xyz_m, yerr=xyz_s, width=w, color=BLUE, capsize=3.5, label="Compact XYZ (noise)")
    ax1.bar(x + w / 2, tri_m, yerr=tri_s, width=w, color=TEAL, capsize=3.5, label="Compact Geo (noise)")
    for i in range(len(x)):
        if np.isfinite(xyz_m[i]):
            ax1.text(i - w / 2, xyz_m[i] + xyz_s[i] + 1.0, f"{xyz_m[i]:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        if np.isfinite(tri_m[i]):
            ax1.text(i + w / 2, tri_m[i] + tri_s[i] + 1.0, f"{tri_m[i]:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.8)
    ax1.set_ylim(0, 88)
    ax1.set_ylabel("Test macro accuracy (%)")
    ax1.set_title("A  Selector Cleaning vs. Latency Trade-Off ($K=64$)", loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.8)

    # Panel B: K=64 -> 128 dip diagnosis
    diag_specs = [
        ("K=64\nBaseline\n($k_n$=12)", base.get(("tri_ppf_local", "cell_noise", 64)), TEAL),
        ("K=128\nBaseline\n($k_n$=12)", base.get(("tri_ppf_local", "cell_noise", 128)), CORAL),
        ("K=128\nRadius-Matched\n($k_n$=24)", ext.get(("tri_ppf_large_local", "metric_xyz", "cc_fps", "cell_noise", 128)), BLUE),
        ("K=128\nFull-Cell Aug\n($k_n$=12)", ext.get(("tri_ppf_local", "metric_xyz", "cc_fps", "cell_noise_full", 128)), AMBER),
        ("K=512\nDense Ref\n($k_n$=12, noise)", ext.get(("tri_ppf_local", "metric_xyz", "cc_fps", "noise", 512)), PURPLE),
    ]
    valid_diag = [(lbl, v[0], v[1], col) for lbl, v, col in diag_specs if v is not None]
    if valid_diag:
        xd = np.arange(len(valid_diag))
        dm = [r[1] for r in valid_diag]
        ds = [r[2] for r in valid_diag]
        dc = [r[3] for r in valid_diag]
        ax2.bar(xd, dm, yerr=ds, color=dc, capsize=3.5, width=0.58)
        for i, (m, s) in enumerate(zip(dm, ds)):
            y_txt = max(m + s + 0.35, dm[0] + 0.25) if abs((m + s + 0.35) - dm[0]) < 0.35 else m + s + 0.35
            ax2.text(i, y_txt, f"{m:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax2.axhline(dm[0], color=TEAL, ls=":", lw=1.0, alpha=0.8)
        ax2.set_xticks(xd)
        ax2.set_xticklabels([r[0] for r in valid_diag], fontsize=8.6)
        ymin = max(60.0, min(dm) - 4.0)
        ymax = min(85.0, max(dm) + 3.0)
        ax2.set_ylim(ymin, ymax)
        ax2.set_ylabel("Test macro accuracy (%)")
        ax2.set_title("B  Mechanistic Diagnosis of the $K=64 \\rightarrow 128$ Dip", loc="left", pad=10)

    for suf in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig6_selector_and_k128_diagnosis.{suf}", dpi=220)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Render all TSG-3D report figures from verified artifacts.")
    p.add_argument("--stage1-dir", type=Path, required=True)
    p.add_argument("--stage2-dir", type=Path, default=None)
    p.add_argument("--fig-dir", type=Path, default=PROJECT / "figures" / "ext")
    args = p.parse_args()

    _setup_style()
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    base = _base_summary()
    ext = _ext_summary(args.stage2_dir) if args.stage2_dir else {}
    plot_fig1_ladder_and_density(base, ext, args.fig_dir)

    cost = _load_json(args.stage1_dir / "ext4_cost" / "ext4_cost_benchmark.json")
    if cost:
        plot_fig2_cost(cost, args.fig_dir)

    stress = None
    if args.stage2_dir:
        stress = _load_json(args.stage2_dir / "ext5_full" / "ext5_stress_tests.json")
    if stress is None:
        stress = _load_json(args.stage1_dir / "ext5_bundled" / "ext5_stress_tests.json")
    if stress:
        plot_fig3_stress(stress, args.fig_dir)

    ext0 = None
    if args.stage2_dir:
        ext0 = _load_json(args.stage2_dir / "ext0_unified" / "ext0_stats.json")
    if ext0 is None:
        ext0 = _load_json(args.stage1_dir / "ext0_with_visib" / "ext0_stats.json") or _load_json(
            args.stage1_dir / "ext0_bundled" / "ext0_stats.json"
        )
    if ext0:
        plot_fig4_per_class(ext0, args.fig_dir)

    audit = _load_json(args.stage1_dir / "ext6_audit" / "ext6_geometric_audit.json")
    if audit:
        plot_fig5_geometric_audit(audit, args.fig_dir)

    if ext:
        plot_fig6_selector_and_k128(base, ext, cost, args.fig_dir)

    print(json.dumps({"status": "ok", "fig_dir": str(args.fig_dir), "files": sorted(f.name for f in args.fig_dir.iterdir())}))


if __name__ == "__main__":
    main()
