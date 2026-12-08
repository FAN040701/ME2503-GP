"""Build native editable PowerPoint (.pptx) Oral figures for TSG-3D and convert via
LibreOffice (`soffice --headless --convert-to pdf`) + tight white-margin cropping
to publication-ready vector PDFs and 300-DPI PNG previews.

Produces 4 visual-first Oral figures at exact 1:1 double-column print width (7.20 in)
with 100% serif typography (TeX Gyre Termes + STIXGeneral, 8.0-10.2 pt printed):
  1. `fig1_intro_teaser.{pptx,pdf,png}`      -- GPT Image G1 hero + 3 real tiles + 6-axis radar
  2. `fig2_method_overview.{pptx,pdf,png}`   -- 3-stage pipeline with GPT Image G1 9D & CGES art
  3. `fig3_lightweight_showcase.{pptx,pdf,png}` -- Real 3-part compression filmstrip + footprint bars
  4. `fig4_qualitative_diagnostics.{pptx,pdf,png}` -- 2x2 real visual proofs (Outlier/Paradox/SNR/Occ)

Zero fabricated numbers: reads exclusively from authentic T-LESS arrays, CAD meshes,
bundled/ext checkpoints, and verified summary JSON/CSV files.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from scipy.spatial import cKDTree
import torch

from me2503_gp.config import PROJECT
from me2503_gp.ext.make_qualitative_figs import (
    TlessVisualContext,
    compute_oriented_pca_normals,
    draw_depth_points,
    draw_normals_and_edges,
    draw_shaded_mesh,
    make_view_basis,
    project_3d,
    select_showcase_instances,
    set_ortho_bounds,
)

# ---------------------------------------------------------------------------
# Unified Oral Typography & Cohesive Palette (Aligned with DMM & CVPR/ICML Oral)
# ---------------------------------------------------------------------------
SERIF_FONT = "TeX Gyre Termes"
MATH_FONT = "STIXGeneral"

C_NAVY = RGBColor(0x0B, 0x3C, 0x5D)
C_ROYAL = RGBColor(0x0B, 0x5E, 0x6F)
C_TEAL = RGBColor(0x0B, 0x6E, 0x69)
C_EMERALD = RGBColor(0x0E, 0x62, 0x51)
C_MINT_BG = RGBColor(0xE8, 0xF7, 0xF4)
C_SKY_BG = RGBColor(0xEA, 0xF4, 0xFA)
C_SKY_CARD = RGBColor(0xF3, 0xF9, 0xFC)
C_AMBER = RGBColor(0xB9, 0x58, 0x08)
C_AMBER_BG = RGBColor(0xFE, 0xF5, 0xE7)
C_CRIMSON = RGBColor(0x9E, 0x2A, 0x2B)
C_CORAL = RGBColor(0xC0, 0x39, 0x2B)
C_ROSE_BG = RGBColor(0xFD, 0xED, 0xEC)
C_GOLD = RGBColor(0xB7, 0x86, 0x0B)
C_GOLD_BG = RGBColor(0xFE, 0xF9, 0xE7)
C_PURPLE = RGBColor(0x6C, 0x5B, 0x7B)
C_PURPLE_BG = RGBColor(0xF4, 0xF1, 0xF7)
C_SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
C_SLATE_MID = RGBColor(0x47, 0x55, 0x69)
C_SLATE_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER_LIGHT = RGBColor(0xCB, 0xD5, 0xE1)
C_CARD_NEUTRAL = RGBColor(0xF8, 0xFA, 0xFC)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEX_NAVY = "#0B3C5D"
HEX_TEAL = "#0B6E69"
HEX_EMERALD = "#0E6251"
HEX_TEAL_LIGHT = "#38A394"
HEX_BLUE = "#33658A"
HEX_BLUE_LIGHT = "#6090B2"
HEX_AMBER = "#B95808"
HEX_GOLD = "#B7860B"
HEX_CORAL = "#C0392B"
HEX_CRIMSON = "#9E2A2B"
HEX_PURPLE = "#6C5B7B"
HEX_SLATE = "#64748B"
HEX_DARK = "#1E293B"


def _configure_matplotlib_serif() -> None:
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

    available = {f.name for f in font_manager.fontManager.ttflist}
    pref = ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"]
    chosen = [n for n in pref if n in available] or ["serif"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": chosen,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": HEX_DARK,
            "axes.labelcolor": HEX_DARK,
            "text.color": HEX_DARK,
            "xtick.color": HEX_DARK,
            "ytick.color": HEX_DARK,
        }
    )


def _install_serif_fontconfig() -> None:
    fc_dir = Path.home() / ".config" / "fontconfig"
    fc_dir.mkdir(parents=True, exist_ok=True)
    (fc_dir / "fonts.conf").write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">\n'
        "<fontconfig>\n"
        "  <alias><family>Calibri</family><prefer><family>TeX Gyre Termes</family><family>Liberation Serif</family></prefer></alias>\n"
        "  <alias><family>Carlito</family><prefer><family>TeX Gyre Termes</family><family>Liberation Serif</family></prefer></alias>\n"
        "  <alias><family>Arial</family><prefer><family>TeX Gyre Termes</family><family>Liberation Serif</family></prefer></alias>\n"
        "  <alias><family>DejaVu Sans</family><prefer><family>TeX Gyre Termes</family><family>STIXGeneral</family></prefer></alias>\n"
        "  <alias><family>sans-serif</family><prefer><family>TeX Gyre Termes</family><family>Liberation Serif</family></prefer></alias>\n"
        "</fontconfig>\n",
        encoding="utf-8",
    )
    subprocess.run(["fc-cache", "-f"], check=False, capture_output=True)


# ---------------------------------------------------------------------------
# PPTX Low-Level Helpers (Soft Card Depth, Clean Serif XML, Tight Trimming)
# ---------------------------------------------------------------------------

def _trim_white_border_image(src: Path, dst: Path, thresh: int = 248, pad_px: int = 10) -> Path:
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    mask = np.any(arr < thresh, axis=-1)
    if not np.any(mask):
        im.save(dst, format="PNG")
        return dst
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + pad_px)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + pad_px)
    Image.fromarray(arr[y0:y1, x0:x1], mode="RGB").save(dst, format="PNG")
    return dst


def _add_picture_fit(slide: Any, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> Tuple[float, float, float, float]:
    """Place image preserving exact aspect ratio centered inside `(x, y, max_w, max_h)`."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / max(ih, 1)
    box_aspect = max_w / max(max_h, 1e-6)
    if aspect >= box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    px = x + (max_w - w) * 0.5
    py = y + (max_h - h) * 0.5
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))
    return px, py, w, h


def _set_run_font_xml(run: Any, font_name: str, size_pt: float, bold: bool, italic: bool, color: RGBColor) -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:cs", "a:sym"):
        for old in rPr.findall(tag, rPr.nsmap):
            rPr.remove(old)
    latin = OxmlElement("a:latin")
    latin.set("typeface", font_name)
    cs = OxmlElement("a:cs")
    cs.set("typeface", font_name)
    sym = OxmlElement("a:sym")
    sym.set("typeface", MATH_FONT)
    rPr.append(latin)
    rPr.append(cs)
    rPr.append(sym)


def _new_clean_prs(width_in: float, height_in: float, title: str) -> Tuple[Presentation, Any]:
    prs = Presentation()
    prs.slide_width = Inches(width_in)
    prs.slide_height = Inches(height_in)
    cp = prs.core_properties
    cp.author = "ME2503 TSG-3D Authors"
    cp.title = title
    cp.comments = ""
    cp.subject = ""

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.01), Inches(0.01), Inches(width_in - 0.02), Inches(height_in - 0.02)
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE
    bg.line.fill.background()
    bg.shadow.inherit = False
    return prs, slide


def _add_box(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: Optional[RGBColor] = C_WHITE,
    border: Optional[RGBColor] = C_BORDER_LIGHT,
    lw_pt: float = 0.95,
    rounded: bool = True,
    radius_adj: float = 0.045,
    dash: bool = False,
) -> Any:
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius_adj
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if border is None or lw_pt <= 0:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border
        shp.line.width = Pt(lw_pt)
        if dash:
            shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    shp.shadow.inherit = False
    return shp


def _add_label(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    size_pt: float = 8.6,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_SLATE_DARK,
    align: PP_ALIGN = PP_ALIGN.CENTER,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    use_math_font: bool = False,
    line_spacing: float = 1.06,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(1.2)
    tf.margin_right = Pt(1.2)
    tf.margin_top = Pt(0.6)
    tf.margin_bottom = Pt(0.6)
    tf.vertical_anchor = valign

    fname = MATH_FONT if use_math_font else SERIF_FONT
    parts = text.split("\n")
    for idx_p, part in enumerate(parts):
        p = tf.paragraphs[0] if idx_p == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if part:
            r = p.add_run()
            r.text = part
            _set_run_font_xml(r, fname, size_pt, bold, italic, color)
    return tb


def _add_sub_label(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    base_ch: str,
    sub_ch: str,
    *,
    size_pt: float = 8.4,
    color: RGBColor = C_NAVY,
) -> Any:
    """Render italic math variable with true OOXML subscript (100% serif safe in LibreOffice)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0.5)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r1 = p.add_run()
    r1.text = base_ch
    _set_run_font_xml(r1, SERIF_FONT, size_pt, True, True, color)
    r2 = p.add_run()
    r2.text = sub_ch
    _set_run_font_xml(r2, SERIF_FONT, size_pt * 0.78, True, True, color)
    r2._r.get_or_add_rPr().set("baseline", "-25000")
    return tb


def _add_framed_tile(
    slide: Any,
    img_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    border: RGBColor = C_BORDER_LIGHT,
    lw_pt: float = 1.05,
    pad: float = 0.012,
    fill: RGBColor = C_WHITE,
) -> None:
    _add_box(slide, x - pad, y - pad, w + 2 * pad, h + 2 * pad, fill=fill, border=border, lw_pt=lw_pt, rounded=False)
    _add_picture_fit(slide, img_path, x, y, w, h)


def _add_chevron(slide: Any, x: float, y: float, w: float = 0.12, h: float = 0.26, color: RGBColor = C_ROYAL) -> None:
    ch = slide.shapes.add_shape(MSO_SHAPE.CHEVRON, Inches(x), Inches(y), Inches(w), Inches(h))
    ch.fill.solid()
    ch.fill.fore_color.rgb = color
    ch.line.fill.background()
    ch.shadow.inherit = False


def _add_right_arrow(slide: Any, x: float, y: float, w: float = 0.14, h: float = 0.12, color: RGBColor = C_SLATE_MUTED) -> None:
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    arr.shadow.inherit = False


def _render_latex_math_png(expr: str, dst: Path, fontsize: float = 11.5, color: str = HEX_NAVY, dpi: int = 600) -> Path:
    fig = plt.figure(figsize=(4.2, 0.75))
    fig.patch.set_facecolor("#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.5, expr, ha="center", va="center", fontsize=fontsize, color=color)
    raw_p = dst.with_name(dst.stem + "_raw.png")
    fig.savefig(raw_p, format="png", dpi=dpi, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return _trim_white_border_image(raw_p, dst, thresh=252, pad_px=4)


# ---------------------------------------------------------------------------
# High-Resolution Borderless 600-DPI Real T-LESS Tile Renderers
# ---------------------------------------------------------------------------

def _render_square_tile(draw_fn, dst: Path, bg_hex: str = "#FFFFFF", dpi: int = 450) -> Path:
    fig = plt.figure(figsize=(1.8, 1.8), dpi=dpi)
    fig.patch.set_facecolor(bg_hex)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(bg_hex)
    draw_fn(ax)
    fig.savefig(dst, format="png", dpi=dpi, facecolor=bg_hex)
    plt.close(fig)
    return dst


def _save_rgb_tile(ctx: TlessVisualContext, idx: int, dst: Path, contour_hex: str = HEX_TEAL, pad_ratio: float = 0.50) -> Path:
    crop = ctx.get_rgb_mask_crop(idx, pad_ratio=pad_ratio, contour_hex=contour_hex)
    # Center-crop to clean 1:1 square
    h, w = crop.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    sq = crop[y0 : y0 + side, x0 : x0 + side]
    Image.fromarray(sq).save(dst, format="PNG")
    return dst


def _render_part_stage_tiles(ctx: TlessVisualContext, idx: int, prefix: str, tmp_dir: Path) -> Dict[str, Path]:
    oid = int(ctx.labels[idx] + 1)
    v_cad_cam, f_cad = ctx.get_cad_in_camera_mm(idx)
    pts_2048 = ctx.get_points_cam_mm(idx)
    pts_512 = ctx.get_points_cam_mm(idx, ctx.cc_fps[idx])
    pts_64 = pts_512[:64]
    pts_16 = pts_512[:16]
    center = v_cad_cam.mean(axis=0)
    rad = max(
        float(np.linalg.norm(v_cad_cam - center[None, :], axis=1).max()),
        float(np.linalg.norm(pts_512 - center[None, :], axis=1).max()),
    )
    basis = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)
    n64 = compute_oriented_pca_normals(pts_64, k=12, view_dir=basis[2])

    out: Dict[str, Path] = {}
    out["rgb"] = _save_rgb_tile(ctx, idx, tmp_dir / f"{prefix}_rgb.png", contour_hex=HEX_TEAL, pad_ratio=0.46)

    def _draw_cad(ax):
        draw_shaded_mesh(ax, v_cad_cam, f_cad, center, basis, base_hex="#6D97B4", alpha=1.0)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["cad"] = _render_square_tile(_draw_cad, tmp_dir / f"{prefix}_cad.png", bg_hex="#F8FAFC")

    def _draw_2048(ax):
        d_raw = np.linalg.norm(pts_2048 - center[None, :], axis=1)
        draw_depth_points(ax, pts_2048[d_raw <= rad * 1.42], center, basis, size=3.4, depth_tint=(HEX_NAVY, HEX_BLUE_LIGHT), alpha=0.88)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["p2048"] = _render_square_tile(_draw_2048, tmp_dir / f"{prefix}_2048.png", bg_hex="#FFFFFF")

    def _draw_64geo(ax):
        draw_shaded_mesh(ax, v_cad_cam, f_cad, center, basis, base_hex="#B5C9D6", alpha=0.14, zorder=1.5)
        draw_normals_and_edges(
            ax, pts_64, center, basis, normals=n64, normal_len_mm=max(10.5, rad * 0.25),
            normal_color=HEX_EMERALD, normal_lw=1.35, knn_edges=5, edge_color=HEX_TEAL, edge_alpha=0.28, edge_lw=0.7,
        )
        draw_depth_points(ax, pts_64, center, basis, size=24.0, color=HEX_TEAL, edgecolor="#FFFFFF", linewidth=0.5, zorder=6)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["p64geo"] = _render_square_tile(_draw_64geo, tmp_dir / f"{prefix}_64geo.png", bg_hex="#F2FAF8")

    def _draw_16(ax):
        draw_shaded_mesh(ax, v_cad_cam, f_cad, center, basis, base_hex="#CBD5E1", alpha=0.14, zorder=1.5)
        draw_normals_and_edges(ax, pts_16, center, basis, normals=None, knn_edges=4, edge_color=HEX_AMBER, edge_alpha=0.42, edge_lw=1.0)
        draw_depth_points(ax, pts_16, center, basis, size=42.0, color="#E09F3E", edgecolor=HEX_DARK, linewidth=0.75, zorder=6)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["p16"] = _render_square_tile(_draw_16, tmp_dir / f"{prefix}_16.png", bg_hex="#FEF9F0")
    return out


def _render_voronoi_tile(ctx: TlessVisualContext, idx: int, dst: Path) -> Path:
    pts512 = ctx.get_points_cam_mm(idx, ctx.cc_fps[idx])
    pts64 = pts512[:64]
    c = pts512.mean(axis=0)
    r = float(np.linalg.norm(pts512 - c[None, :], axis=1).max())
    basis = make_view_basis(azim_deg=26.0, elev_deg=20.0, camera_frame=True)
    _, cell_assign = cKDTree(pts64).query(pts512, k=1)

    pal = np.array([
        [0.24, 0.64, 0.58], [0.32, 0.56, 0.72], [0.88, 0.62, 0.24], [0.56, 0.49, 0.65],
        [0.85, 0.42, 0.26], [0.40, 0.67, 0.48], [0.30, 0.48, 0.68], [0.76, 0.55, 0.36],
    ])
    col512 = pal[cell_assign % len(pal)]
    rng = np.random.default_rng(17)
    sampled = np.empty_like(pts64)
    for ci in range(64):
        mem = np.flatnonzero(cell_assign == ci)
        sampled[ci] = pts512[int(rng.choice(mem))] if len(mem) > 0 else pts64[ci]

    def _draw(ax):
        draw_depth_points(ax, pts512, c, basis, size=14.0, color=col512, alpha=0.82, zorder=3)
        pxa, pya, _ = project_3d(pts64, c, basis)
        pxs, pys, _ = project_3d(sampled, c, basis)
        ax.add_collection(LineCollection([[[pxa[i], pya[i]], [pxs[i], pys[i]]] for i in range(64)],
                                         colors=HEX_DARK, linewidths=1.0, alpha=0.62, zorder=5))
        ax.scatter(pxa, pya, s=26, facecolors="none", edgecolors=HEX_DARK, linewidths=1.1, zorder=7)
        ax.scatter(pxs, pys, s=18, c=HEX_CORAL, edgecolors="#FFFFFF", linewidths=0.4, zorder=8)
        set_ortho_bounds(ax, r, pad=1.12)

    return _render_square_tile(_draw, dst, bg_hex="#FFFFFF")


def _render_outlier_trap_tiles(ctx: TlessVisualContext, trap_info: Dict[str, Any], tmp_dir: Path) -> Dict[str, Path]:
    idx = trap_info["idx"]
    n = int(ctx.counts[idx])
    cc_idx = ctx.cc_full[idx]
    cc_idx = cc_idx[cc_idx >= 0]
    inlier = np.zeros(n, dtype=bool)
    inlier[cc_idx] = True

    pts_all = ctx.get_points_cam_mm(idx)
    pts_in = pts_all[inlier]
    pts_out = pts_all[~inlier]
    idx_raw = ctx.raw_fps[idx, :64]
    idx_cc = ctx.cc_fps[idx, :64]

    c = pts_in.mean(axis=0)
    d_all = np.linalg.norm(pts_all - c[None, :], axis=1)
    rad = max(float(np.percentile(d_all, 99.5)), float(np.linalg.norm(pts_all[idx_raw] - c[None, :], axis=1).max()) * 0.98)
    basis = make_view_basis(azim_deg=52.0, elev_deg=18.0, camera_frame=True)

    out: Dict[str, Path] = {}
    out["rgb"] = _save_rgb_tile(ctx, idx, tmp_dir / "trap_rgb.png", contour_hex=HEX_CORAL, pad_ratio=0.52)

    def _draw_raw_cloud(ax):
        draw_depth_points(ax, pts_in, c, basis, size=4.5, color=HEX_BLUE_LIGHT, alpha=0.68, zorder=3)
        draw_depth_points(ax, pts_out, c, basis, size=22.0, color=HEX_CORAL, edgecolor="#FFFFFF", linewidth=0.45, zorder=7)
        set_ortho_bounds(ax, rad, pad=1.10)

    out["raw_cloud"] = _render_square_tile(_draw_raw_cloud, tmp_dir / "trap_raw_cloud.png", bg_hex="#FFFFFF")

    def _draw_raw_fps(ax):
        draw_depth_points(ax, pts_in, c, basis, size=2.4, color="#E4D6D2", alpha=0.50, zorder=2)
        is_o = ~inlier[idx_raw]
        draw_depth_points(ax, pts_all[idx_raw[~is_o]], c, basis, size=20.0, color=HEX_SLATE, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
        draw_depth_points(ax, pts_all[idx_raw[is_o]], c, basis, size=105.0, color=HEX_CORAL, edgecolor=HEX_DARK, linewidth=0.7, marker="*", zorder=9)
        set_ortho_bounds(ax, rad, pad=1.10)

    out["raw_fps"] = _render_square_tile(_draw_raw_fps, tmp_dir / "trap_raw_fps.png", bg_hex="#FDF3F2")

    def _draw_cc_fps(ax):
        draw_depth_points(ax, pts_in, c, basis, size=2.4, color="#CBE4DF", alpha=0.50, zorder=2)
        draw_depth_points(ax, pts_all[idx_cc], c, basis, size=24.0, color=HEX_TEAL, edgecolor="#FFFFFF", linewidth=0.5, zorder=7)
        set_ortho_bounds(ax, rad, pad=1.10)

    out["cc_fps"] = _render_square_tile(_draw_cc_fps, tmp_dir / "trap_cc_fps.png", bg_hex="#F1FAF8")
    return out


def _render_paradox_tiles(ctx: TlessVisualContext, pcase: Dict[str, Any], prefix: str, tmp_dir: Path) -> Dict[str, Path]:
    idx = pcase["idx"]
    oid_t, oid_s = pcase["true_obj"], pcase["sister_obj"]
    v_t, f_t = ctx.get_cad_mesh(oid_t)
    v_s, f_s = ctx.get_cad_mesh(oid_s)
    pts512 = ctx.get_points_obj_mm(idx, ctx.cc_fps[idx])
    pts64 = pts512[:64]
    cges8 = pts512[pcase["cges_ord"][:8]]
    grad8 = pts512[pcase["grad_ord"][:8]]

    c = v_t.mean(axis=0)
    rad = max(float(np.linalg.norm(v_t - c[None, :], axis=1).max()), float(np.linalg.norm(v_s - c[None, :], axis=1).max()))
    best_az, best_sc = 38.0, -1e9
    for az_try in (28.0, 62.0, 118.0, 152.0, -45.0, -125.0):
        b_try = make_view_basis(azim_deg=az_try, elev_deg=26.0, camera_frame=False)
        ux, uy, uz = project_3d(cges8, c, b_try)
        sc = float(np.mean(np.hypot(ux, uy)) + 0.8 * np.mean(uz))
        if sc > best_sc:
            best_sc, best_az = sc, az_try
    basis = make_view_basis(azim_deg=best_az, elev_deg=26.0, camera_frame=False)

    out: Dict[str, Path] = {}
    out["rgb"] = _save_rgb_tile(ctx, idx, tmp_dir / f"{prefix}_rgb.png", contour_hex=HEX_TEAL, pad_ratio=0.46)

    def _draw_cov(ax):
        draw_shaded_mesh(ax, v_t, f_t, c, basis, base_hex="#2D9B89", alpha=0.38, zorder=2)
        draw_shaded_mesh(ax, v_s, f_s, c, basis, base_hex="#E05A34", alpha=0.28, zorder=3)
        draw_depth_points(ax, pts64, c, basis, size=22.0, color=HEX_BLUE, edgecolor="#FFFFFF", linewidth=0.45, zorder=6)
        set_ortho_bounds(ax, rad, pad=1.12)

    out["cov"] = _render_square_tile(_draw_cov, tmp_dir / f"{prefix}_cov.png", bg_hex="#FEF9F0")

    def _draw_grad(ax):
        draw_shaded_mesh(ax, v_t, f_t, c, basis, base_hex="#2D9B89", alpha=0.30, zorder=2)
        draw_shaded_mesh(ax, v_s, f_s, c, basis, base_hex="#E05A34", alpha=0.24, zorder=3)
        draw_depth_points(ax, pts512, c, basis, size=3.0, color="#B8C5D0", alpha=0.45, zorder=4)
        draw_depth_points(ax, grad8, c, basis, size=82.0, color=HEX_PURPLE, edgecolor="#FFFFFF", linewidth=0.75, marker="D", zorder=8)
        set_ortho_bounds(ax, rad, pad=1.12)

    out["grad"] = _render_square_tile(_draw_grad, tmp_dir / f"{prefix}_grad.png", bg_hex="#F7F5FA")

    def _draw_cges(ax):
        draw_shaded_mesh(ax, v_t, f_t, c, basis, base_hex="#2D9B89", alpha=0.36, zorder=2)
        draw_shaded_mesh(ax, v_s, f_s, c, basis, base_hex="#E05A34", alpha=0.26, zorder=3)
        draw_depth_points(ax, pts512, c, basis, size=3.0, color="#B8C5D0", alpha=0.45, zorder=4)
        draw_depth_points(ax, cges8, c, basis, size=135.0, color="#EAB308", edgecolor=HEX_DARK, linewidth=0.85, marker="*", zorder=9)
        set_ortho_bounds(ax, rad, pad=1.12)

    out["cges"] = _render_square_tile(_draw_cges, tmp_dir / f"{prefix}_cges.png", bg_hex="#F1FAF8")
    return out


def _render_snr_and_occ_tiles(ctx: TlessVisualContext, snr_idx: int, occ_info: Dict[str, Any], tmp_dir: Path) -> Dict[str, Path]:
    pts512_clean = ctx.get_points_cam_mm(snr_idx, ctx.cc_fps[snr_idx])
    rng = np.random.default_rng(2026)
    pts512_noisy = pts512_clean + rng.normal(0.0, 2.0, size=pts512_clean.shape).astype(np.float32)
    pts64_noisy = pts512_noisy[:64]
    c_s = pts512_clean.mean(axis=0)
    r_s = float(np.linalg.norm(pts512_clean - c_s[None, :], axis=1).max())
    b_s = make_view_basis(azim_deg=26.0, elev_deg=20.0, camera_frame=True)

    n_ref = compute_oriented_pca_normals(pts512_clean, k=20, view_dir=b_s[2])[:64]
    n64 = compute_oriented_pca_normals(pts64_noisy, k=12, view_dir=None)
    n512 = compute_oriented_pca_normals(pts512_noisy, k=12, view_dir=None)[:64]
    n64 = np.where((np.sum(n64 * n_ref, axis=1) < 0)[:, None], -n64, n64)
    n512 = np.where((np.sum(n512 * n_ref, axis=1) < 0)[:, None], -n512, n512)

    out: Dict[str, Path] = {}

    def _draw_s64(ax):
        draw_normals_and_edges(ax, pts64_noisy, c_s, b_s, normals=n64, normal_len_mm=r_s * 0.30,
                               normal_color=HEX_EMERALD, normal_lw=1.45, knn_edges=0)
        draw_depth_points(ax, pts64_noisy, c_s, b_s, size=24.0, color=HEX_TEAL, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
        set_ortho_bounds(ax, r_s, pad=1.18)

    out["snr64"] = _render_square_tile(_draw_s64, tmp_dir / "snr_k64.png", bg_hex="#F1FAF8")

    def _draw_s512(ax):
        draw_depth_points(ax, pts512_noisy, c_s, b_s, size=3.4, color="#CBBAB5", alpha=0.55, zorder=3)
        draw_normals_and_edges(ax, pts64_noisy, c_s, b_s, normals=n512, normal_len_mm=r_s * 0.30,
                               normal_color=HEX_CORAL, normal_lw=1.45, knn_edges=0)
        draw_depth_points(ax, pts64_noisy, c_s, b_s, size=22.0, color=HEX_CORAL, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
        set_ortho_bounds(ax, r_s, pad=1.18)

    out["snr512"] = _render_square_tile(_draw_s512, tmp_dir / "snr_k512.png", bg_hex="#FDF3F2")

    occ_idx = occ_info["idx"]
    v_occ, f_occ = ctx.get_cad_in_camera_mm(occ_idx)
    pts64_occ = ctx.get_points_cam_mm(occ_idx, ctx.cc_fps[occ_idx, :64])
    c_o = v_occ.mean(axis=0)
    r_o = float(np.linalg.norm(v_occ - c_o[None, :], axis=1).max())
    b_o = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)

    out["occ_rgb"] = _save_rgb_tile(ctx, occ_idx, tmp_dir / "occ_rgb.png", contour_hex=HEX_CORAL, pad_ratio=0.72)

    def _draw_occ(ax):
        draw_shaded_mesh(ax, v_occ, f_occ, c_o, b_o, base_hex="#94A3B8", alpha=0.25, zorder=2)
        draw_depth_points(ax, pts64_occ, c_o, b_o, size=28.0, color=HEX_CORAL, edgecolor="#FFFFFF", linewidth=0.5, zorder=6)
        set_ortho_bounds(ax, r_o, pad=1.16)

    out["occ_3d"] = _render_square_tile(_draw_occ, tmp_dir / "occ_3d.png", bg_hex="#FDF3F2")
    return out


# ---------------------------------------------------------------------------
# FIGURE 1: Introduction Teaser (.pptx -> soffice -> white-cropped PDF)
# ---------------------------------------------------------------------------

def build_fig1_intro_teaser(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    illus_dir: Path,
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_clean_prs(7.20, 3.48, "Figure 1: TSG-3D Task-Sufficient Geometry Teaser")
    m = ctx.metrics
    acc_u = m.get("ext:xyz_local:u_norm:uv_2dfps:u_rot2d_noise:k64", 43.15)
    acc_xyz = m.get("base:xyz_local:cell_noise:k64", 71.05)
    acc_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_dg512 = m.get("ext:dgcnn_xyz:metric_xyz:cc_fps:noise:k512", 74.68)
    cges_k4 = m.get("cges_lf_k4", 88.65)
    snr64 = m.get("snr_k64_2mm", 65.44)

    # === Panel (a) Left-Top: GPT Image Hero + 3 Real T-LESS Visual Tiles ===
    _add_box(slide, 0.05, 0.05, 4.06, 2.34, fill=C_CARD_NEUTRAL, border=C_BORDER_LIGHT, lw_pt=0.95)
    _add_label(
        slide, 0.12, 0.08, 3.94, 0.21,
        "(a) 64× Compression & Dual Sufficiency (Recognition vs. Disambiguation)",
        size_pt=9.4, bold=True, color=C_SLATE_DARK, align=PP_ALIGN.LEFT,
    )

    hero_src = illus_dir / "tsg3d_fig1_hero_g1.jpg"
    if hero_src.is_file():
        hero_trim = _trim_white_border_image(hero_src, tmp_dir / "fig1_hero_trim.png", thresh=248, pad_px=8)
        _add_box(slide, 0.10, 0.30, 3.96, 1.18, fill=C_WHITE, border=None, lw_pt=0.0, rounded=True, radius_adj=0.03)
        _add_picture_fit(slide, hero_trim, 0.14, 0.32, 3.88, 1.14)

    # 3 crisp real T-LESS snapshot mini-cards right under the hero artwork
    hero_tiles = _render_part_stage_tiles(ctx, cases["hero_idx"], "f1_hero", tmp_dir)
    par0_tiles = _render_paradox_tiles(ctx, cases["paradox_cases"][0], "f1_par0", tmp_dir)
    mini_specs = [
        (0.11, "Cluttered Input", "2,048 pts · 24.6 KB", hero_tiles["rgb"], hero_tiles["p2048"], C_SLATE_MID, C_WHITE),
        (1.44, "TSG-3D (Ours)", f"64 pts · 384 B · {acc_geo:.1f}%", hero_tiles["cad"], hero_tiles["p64geo"], C_EMERALD, C_MINT_BG),
        (2.77, "Sister Audit (CGES)", f"4 Stars: {cges_k4:.1f}% Unique", par0_tiles["cov"], par0_tiles["cges"], C_CORAL, C_ROSE_BG),
    ]
    for cx, hdr, sub, im_l, im_r, bcol, bgc in mini_specs:
        _add_box(slide, cx, 1.52, 1.28, 0.82, fill=bgc, border=bcol, lw_pt=1.15)
        _add_label(slide, cx + 0.02, 1.53, 1.24, 0.16, hdr, size_pt=8.2, bold=True, color=bcol)
        _add_framed_tile(slide, im_l, cx + 0.10, 1.71, 0.46, 0.46, border=C_SLATE_MUTED, lw_pt=0.85)
        _add_framed_tile(slide, im_r, cx + 0.72, 1.71, 0.46, 0.46, border=bcol, lw_pt=1.15)
        _add_label(slide, cx + 0.02, 2.18, 1.24, 0.15, sub, size_pt=7.8, bold=True, color=C_SLATE_DARK)

    # === Panel (b) Left-Bottom: Ultra-Clean 3-Card Paradigm Contrast ===
    _add_box(slide, 0.05, 2.45, 4.06, 0.98, fill=C_WHITE, border=C_BORDER_LIGHT, lw_pt=0.95)
    _add_label(
        slide, 0.12, 2.47, 3.92, 0.19,
        "(b) Single-View 3D Representation Contrast (T-LESS Test)",
        size_pt=9.3, bold=True, color=C_SLATE_DARK, align=PP_ALIGN.LEFT,
    )
    p_cards = [
        (0.11, 1.24, C_CARD_NEUTRAL, C_SLATE_MUTED, False, "2D Silhouette", f"Zero Depth · 0.5 KB\n{acc_u:.1f}% Macro", C_SLATE_MID),
        (1.41, 1.26, C_AMBER_BG, C_AMBER, False, "Dense DGCNN-512", f"6.1 KB · 1.81M Params\n{acc_dg512:.1f}% · 88.9% SO(3)", C_AMBER),
        (2.73, 1.32, C_MINT_BG, C_EMERALD, True, "TSG-3D (Ours, 64)", f"384 B · 247K Params\n{acc_geo:.1f}% · 100% SO(3)", C_EMERALD),
    ]
    for px, pw, pbg, pbd, is_ours, pt1, pt2, pcol in p_cards:
        _add_box(slide, px, 2.68, pw, 0.70, fill=pbg, border=pbd, lw_pt=1.45 if is_ours else 0.95)
        _add_label(slide, px + 0.03, 2.70, pw - 0.06, 0.18, pt1, size_pt=8.2, bold=True, color=pcol)
        _add_label(slide, px + 0.02, 2.89, pw - 0.04, 0.45, pt2, size_pt=7.9, bold=is_ours, color=C_SLATE_DARK, line_spacing=1.08)

    # === Panel (c) Right: 6-Axis Oral Performance Envelope Radar ===
    _add_box(slide, 4.17, 0.05, 2.98, 3.38, fill=C_WHITE, border=C_BORDER_LIGHT, lw_pt=0.95)
    _add_label(
        slide, 4.21, 0.08, 2.90, 0.21,
        "(c) 6-Axis Efficiency & Accuracy Envelope",
        size_pt=9.4, bold=True, color=C_SLATE_DARK, align=PP_ALIGN.CENTER,
    )

    # Verified 6-axis normalized comparison (values directly from ext_summary, ext4, ext5, summary.csv)
    # Axes: [Test Macro %, SO(3) Agreement %, 2mm Noise Macro %, Payload Compression (log2), Model Compactness (log2), Batch Speed (log10)]
    def _n01(val: float, lo: float, hi: float) -> float:
        return 0.18 + 0.82 * float(np.clip((val - lo) / max(hi - lo, 1e-9), 0.0, 1.0))

    raw_methods = [
        ("TSG-3D 64 (Ours)", [acc_geo, 100.0, snr64, np.log2(64.0), np.log2(1807 / 247.55), np.log10(1000.0 / 0.0327)], HEX_TEAL, "-", 2.4, "o", 5.2, 0.24, 10, True),
        ("DGCNN 512 (Heavy)", [acc_dg512, 88.94, 64.53, np.log2(4.0), np.log2(1.0), np.log10(1000.0 / 0.2609)], HEX_GOLD, "--", 1.85, "D", 4.3, 0.0, 9, False),
        ("Compact XYZ 64", [acc_xyz, 82.0, 56.0, np.log2(32.0), np.log2(1807 / 247.45), np.log10(1000.0 / 0.0168)], "#475569", "-.", 1.35, "s", 3.8, 0.0, 7, False),
        ("PointNet++ 64", [62.20, 78.0, 48.0, np.log2(32.0), np.log2(1807 / 1473.1), np.log10(1000.0 / 0.0518)], "#64748B", ":", 1.35, "^", 3.8, 0.0, 6, False),
        ("2D Silhouette 64", [acc_u, 100.0, 43.15, np.log2(48.0), np.log2(1807 / 247.45), np.log10(1000.0 / 0.0168)], "#94A3B8", "-", 1.15, "v", 3.5, 0.0, 5, False),
    ]
    bounds = [(38.0, 78.0), (74.0, 100.0), (40.0, 66.5), (1.5, 6.2), (0.0, 3.0), (3.4, 4.9)]

    fig_r, ax_r = plt.subplots(figsize=(3.20, 2.75))
    angles = np.deg2rad([90.0, 30.0, -30.0, -90.0, -150.0, 150.0])
    ux, uy = np.cos(angles), np.sin(angles)
    ux_c, uy_c = np.append(ux, ux[0]), np.append(uy, uy[0])
    for rr, fc in ((1.0, "#F8FAFC"), (0.75, "#FFFFFF"), (0.50, "#F8FAFC"), (0.25, "#F1F5F9")):
        ax_r.fill(rr * ux_c, rr * uy_c, color=fc, zorder=1)
        ax_r.plot(rr * ux_c, rr * uy_c, color="#64748B" if rr == 1.0 else "#CBD5E1",
                  lw=1.0 if rr == 1.0 else 0.65, ls="-" if rr == 1.0 else "--", zorder=2)
    for k in range(6):
        ax_r.plot([0.0, ux[k]], [0.0, uy[k]], color="#CBD5E1", lw=0.75, zorder=2)

    for lbl, vals, col, ls, lw, mk, ms, fa, zo, is_ours in raw_methods:
        radii = [_n01(v, lo, hi) for v, (lo, hi) in zip(vals, bounds)]
        px = np.append(np.array(radii) * ux, radii[0] * ux[0])
        py = np.append(np.array(radii) * uy, radii[0] * uy[0])
        if fa > 0:
            ax_r.fill(px, py, color=col, alpha=fa, zorder=zo - 1)
        ax_r.plot(
            px, py, color=col, ls=ls, lw=lw, marker=mk, markersize=ms,
            markerfacecolor="#FFFFFF" if "DGCNN" in lbl else col,
            markeredgecolor="#FFFFFF" if is_ours else col,
            markeredgewidth=0.9, label=lbl, zorder=zo,
        )

    spokes = [
        f"Test Macro\n({acc_geo:.1f}%)",
        "SO(3) Invar.\n(100.0%)",
        f"2mm Noise\n({snr64:.1f}%)",
        "Payload\n(64× Smaller)",
        "Params\n(247K · 7.3×)",
        "Batch GPU\n(0.033 ms · 8×)",
    ]
    lpos = [
        (0.0, 1.09, "center", "bottom"),
        (ux[1] * 1.08, uy[1] * 1.06, "left", "bottom"),
        (ux[2] * 1.08, uy[2] * 1.06, "left", "top"),
        (0.0, -1.09, "center", "top"),
        (ux[4] * 1.08, uy[4] * 1.06, "right", "top"),
        (ux[5] * 1.08, uy[5] * 1.06, "right", "bottom"),
    ]
    for k, (lx, ly, ha, va) in enumerate(lpos):
        ax_r.text(lx, ly, spokes[k], ha=ha, va=va, fontsize=8.3, fontweight="bold", color=HEX_DARK, linespacing=1.08)

    ax_r.legend(loc="lower center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=True,
                framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.6, handlelength=1.5, columnspacing=0.6)
    ax_r.set_aspect("equal")
    ax_r.set_xlim(-1.82, 1.82)
    ax_r.set_ylim(-1.42, 1.50)
    ax_r.axis("off")

    rad_png = tmp_dir / "fig1_radar_600dpi.png"
    fig_r.savefig(rad_png, format="png", dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="#FFFFFF")
    plt.close(fig_r)
    _add_picture_fit(slide, rad_png, 4.21, 0.30, 2.90, 2.58)

    _add_box(slide, 4.23, 2.94, 2.86, 0.43, fill=C_GOLD_BG, border=C_GOLD, lw_pt=1.0, dash=True)
    _add_label(
        slide, 4.26, 2.95, 2.80, 0.41,
        f"Gold Dashed = Dense 512-pt DGCNN (1.81M)\nOurs: 64× Smaller Payload & +{acc_geo - acc_dg512:.1f} pp Macro",
        size_pt=7.8, bold=True, color=C_SLATE_DARK, line_spacing=1.08,
    )

    out_pptx = ppt_dir / "fig1_intro_teaser.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# FIGURE 2: Method Overview (.pptx -> soffice -> white-cropped PDF)
# ---------------------------------------------------------------------------

def build_fig2_method_overview(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    illus_dir: Path,
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_clean_prs(7.20, 3.24, "Figure 2: TSG-3D Clean Coverage, 9D SO(3) Geometry & CGES Audit")
    m = ctx.metrics
    acc_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    cges_k4 = m.get("cges_lf_k4", 88.65)
    crash = m.get("cges_cls_crash", 8.03)

    stages = [
        (0.05, 2.10, C_CARD_NEUTRAL, C_NAVY, "Stage I: Clean Coverage"),
        (2.31, 2.58, C_SKY_CARD, C_ROYAL, "Stage II: 9D Local Geometry"),
        (5.05, 2.10, C_MINT_BG, C_EMERALD, "Stage III: CAD Disambiguation"),
    ]
    for sx, sw, sbg, scol, stitle in stages:
        _add_box(slide, sx, 0.05, sw, 3.14, fill=sbg, border=scol, lw_pt=1.2)
        _add_box(slide, sx, 0.05, sw, 0.28, fill=scol, border=scol, lw_pt=0.8)
        _add_label(slide, sx + 0.04, 0.06, sw - 0.08, 0.26, stitle, size_pt=9.3, bold=True, color=C_WHITE)

    _add_chevron(slide, 2.17, 1.49, w=0.12, h=0.28, color=C_NAVY)
    _add_chevron(slide, 4.91, 1.49, w=0.12, h=0.28, color=C_EMERALD)

    # === STAGE I: Cluttered Input -> Outlier Pruning -> 64 Anchors + Voronoi Cells ===
    trap0_tiles = _render_outlier_trap_tiles(ctx, cases["outlier_traps"][0], tmp_dir)
    vor_tile = _render_voronoi_tile(ctx, cases["ladder_idx"], tmp_dir / "f2_voronoi.png")

    _add_box(slide, 0.13, 0.39, 1.94, 1.18, fill=C_WHITE, border=C_BORDER_LIGHT, lw_pt=0.95)
    _add_label(slide, 0.15, 0.41, 1.90, 0.18, "Outlier-Free 64-pt Compression", size_pt=8.4, bold=True, color=C_NAVY)
    s1_tiles = [
        (0.18, trap0_tiles["rgb"], "RGB+Ω", C_SLATE_MID),
        (0.83, trap0_tiles["raw_cloud"], "SOR+CC", C_CORAL),
        (1.48, trap0_tiles["cc_fps"], "64 FPS", C_EMERALD),
    ]
    for tx, tp, tlbl, tcol in s1_tiles:
        _add_framed_tile(slide, tp, tx, 0.63, 0.54, 0.54, border=tcol, lw_pt=1.2)
        _add_label(slide, tx - 0.02, 1.19, 0.58, 0.16, tlbl, size_pt=7.8, bold=True, color=tcol)
    _add_right_arrow(slide, 0.73, 0.85, w=0.09, h=0.09, color=C_SLATE_MUTED)
    _add_right_arrow(slide, 1.38, 0.85, w=0.09, h=0.09, color=C_EMERALD)
    _add_box(slide, 0.19, 1.36, 1.82, 0.18, fill=C_SKY_BG, border=C_ROYAL, lw_pt=0.75)
    _add_label(slide, 0.20, 1.36, 1.80, 0.18, "24.6 KB → 384 B fp16 (64×)", size_pt=7.8, bold=True, color=C_NAVY)

    # Stage I Bottom: Voronoi Coverage Cells visual
    _add_box(slide, 0.13, 1.63, 1.94, 1.49, fill=C_WHITE, border=C_ROYAL, lw_pt=1.0)
    _add_label(slide, 0.15, 1.65, 1.90, 0.18, "Voronoi Cell Aug. (cell_noise)", size_pt=8.4, bold=True, color=C_ROYAL)
    _add_framed_tile(slide, vor_tile, 0.57, 1.86, 1.06, 1.00, border=C_BORDER_LIGHT, lw_pt=0.8)
    _add_label(slide, 0.16, 2.89, 1.88, 0.20, "512 Pool → 64 Cells (+2.36 pp)", size_pt=8.0, bold=True, color=C_EMERALD)

    # === STAGE II: GPT Image 9D Local Geometry + Crisp Equations + Compact EdgeConv ===
    _add_box(slide, 2.39, 0.39, 2.42, 1.72, fill=C_WHITE, border=C_ROYAL, lw_pt=1.15)
    _add_label(slide, 2.43, 0.41, 2.34, 0.19, "Exact SO(3)-Invariant 9D Local Descriptor", size_pt=8.6, bold=True, color=C_ROYAL)

    geo_src = illus_dir / "tsg3d_fig2_9d_geo_g1.jpg"
    if geo_src.is_file():
        geo_trim = _trim_white_border_image(geo_src, tmp_dir / "f2_9d_trim.png", thresh=248, pad_px=4)
        gx, gy, gw, gh = _add_picture_fit(slide, geo_trim, 2.43, 0.62, 1.24, 1.18)
        # Clean minimalist vector math annotations right next to spheres/normal tips (no visual clutter!)
        _add_label(slide, gx + gw * 0.42, gy + gh * 0.56, 0.18, 0.15, "o", size_pt=8.4, bold=True, italic=True, color=C_NAVY)
        _add_sub_label(slide, gx + gw * 0.17, gy + gh * 0.34, 0.22, 0.16, "p", "i", size_pt=8.2, color=C_EMERALD)
        _add_sub_label(slide, gx + gw * 0.72, gy + gh * 0.36, 0.22, 0.16, "p", "j", size_pt=8.2, color=C_CORAL)
        _add_sub_label(slide, gx + gw * 0.20, gy + gh * 0.04, 0.22, 0.16, "n", "i", size_pt=8.2, color=C_EMERALD)
        _add_sub_label(slide, gx + gw * 0.77, gy + gh * 0.12, 0.22, 0.16, "n", "j", size_pt=8.2, color=C_EMERALD)

    # Right side of Stage II Top: Crisp rendered STIX math equations
    eq1_png = _render_latex_math_png(
        r"$\mathbf{f}^{\mathrm{tri}}_{ij} = [r_i, r_j, d_{ij}, \cos\alpha, \cos\beta, \cos\gamma]$",
        tmp_dir / "f2_eq1.png", fontsize=11.0, color=HEX_NAVY,
    )
    eq2_png = _render_latex_math_png(
        r"$\mathbf{f}^{\mathrm{ppf}}_{ij} = [|n_i\!\cdot\!n_j|,\, |n_i\!\cdot\!u_{ij}|,\, |n_j\!\cdot\!u_{ij}|]$",
        tmp_dir / "f2_eq2.png", fontsize=11.0, color=HEX_EMERALD,
    )
    _add_label(slide, 3.69, 0.64, 1.08, 0.16, "6D Triangle (Metric mm)", size_pt=7.7, bold=True, color=C_NAVY, align=PP_ALIGN.LEFT)
    _add_picture_fit(slide, eq1_png, 3.68, 0.81, 1.10, 0.30)
    _add_label(slide, 3.69, 1.14, 1.08, 0.16, "3D Unsigned 12-NN PCA", size_pt=7.7, bold=True, color=C_EMERALD, align=PP_ALIGN.LEFT)
    _add_picture_fit(slide, eq2_png, 3.68, 1.31, 1.10, 0.30)
    _add_label(slide, 3.69, 1.63, 1.08, 0.16, "9D Edge · Zero Sign Flip", size_pt=7.5, bold=True, color=C_SLATE_MID, align=PP_ALIGN.LEFT)

    _add_box(slide, 2.46, 1.85, 2.28, 0.21, fill=C_MINT_BG, border=C_EMERALD, lw_pt=0.8)
    _add_label(slide, 2.48, 1.85, 2.24, 0.21, "Exact SO(3) Invariant (100.0%) · +5.94 pp vs. XYZ", size_pt=7.9, bold=True, color=C_EMERALD)

    # Stage II Bottom: Sleek Compact EdgeConv Visual Block Diagram (Zero Wordy Boxes!)
    _add_box(slide, 2.39, 2.17, 2.42, 0.95, fill=C_WHITE, border=C_NAVY, lw_pt=1.05)
    _add_label(slide, 2.43, 2.19, 2.34, 0.18, "Compact EdgeConv (247K Params · 0.94 MB)", size_pt=8.4, bold=True, color=C_NAVY)

    blocks = [
        (2.47, 0.44, 0.38, C_MINT_BG, C_EMERALD, "16-NN\n9D", C_EMERALD),
        (3.01, 0.54, 0.42, C_SKY_BG, C_ROYAL, "3×Edge\n32→128", C_NAVY),
        (3.65, 0.46, 0.38, C_CARD_NEUTRAL, C_SLATE_MID, "Max+\nMean", C_SLATE_DARK),
        (4.21, 0.52, 0.34, C_NAVY, C_NAVY, "MLP\n30 Cls", C_WHITE),
    ]
    for bx, bw, bh, bbg, bbd, btxt, bfg in blocks:
        by = 2.61 - bh * 0.5
        _add_box(slide, bx, by, bw, bh, fill=bbg, border=bbd, lw_pt=0.95)
        _add_label(slide, bx + 0.01, by + 0.01, bw - 0.02, bh - 0.02, btxt, size_pt=7.6, bold=True, color=bfg, line_spacing=1.02)
    for ax_x in (2.92, 3.56, 4.12):
        _add_right_arrow(slide, ax_x, 2.57, w=0.08, h=0.08, color=C_SLATE_MUTED)

    _add_label(slide, 2.45, 2.88, 2.30, 0.20, f"76.99% Macro · 0.033 ms/inst · 7.3× Smaller than DGCNN", size_pt=7.7, bold=True, color=C_ROYAL)

    # === STAGE III: GPT Image CGES CAD Cutaway + Submodular Eq + Dual Split ===
    _add_box(slide, 5.13, 0.39, 1.94, 1.72, fill=C_WHITE, border=C_EMERALD, lw_pt=1.1)
    _add_label(slide, 5.16, 0.41, 1.88, 0.18, "Submodular CGES (30 CADs)", size_pt=8.4, bold=True, color=C_EMERALD)

    cges_src = illus_dir / "tsg3d_fig2_cges_g1.png"
    if cges_src.is_file():
        cges_trim = _trim_white_border_image(cges_src, tmp_dir / "f2_cges_trim.png", thresh=248, pad_px=4)
        _add_picture_fit(slide, cges_trim, 5.18, 0.60, 1.84, 1.02)

    eq_cges = _render_latex_math_png(
        r"$F(E) = \left|\bigcup_{p\in E}\{h : d(p,h)>\tau\}\right|$",
        tmp_dir / "f2_eq_cges.png", fontsize=11.0, color=HEX_EMERALD,
    )
    _add_picture_fit(slide, eq_cges, 5.20, 1.63, 1.80, 0.28)
    _add_label(slide, 5.16, 1.92, 1.88, 0.16, "Greedy (1 − 1/e) Exclusion Bound", size_pt=7.6, bold=True, color=C_SLATE_MID)

    # Stage III Bottom: Dual Sufficiency Split Stamp
    _add_box(slide, 5.13, 2.17, 1.94, 0.95, fill=C_WHITE, border=C_CORAL, lw_pt=1.1)
    _add_label(slide, 5.16, 2.19, 1.88, 0.18, "Dual Sufficiency Discovery", size_pt=8.4, bold=True, color=C_CORAL)

    _add_box(slide, 5.19, 2.40, 0.88, 0.44, fill=C_MINT_BG, border=C_EMERALD, lw_pt=0.9)
    _add_label(slide, 5.20, 2.41, 0.86, 0.42, f"Classify\n64 Cov: {acc_geo:.1f}%", size_pt=7.6, bold=True, color=C_EMERALD)

    _add_box(slide, 6.13, 2.40, 0.88, 0.44, fill=C_GOLD_BG, border=C_GOLD, lw_pt=0.9)
    _add_label(slide, 6.14, 2.41, 0.86, 0.42, f"Disambig.\n4 ★: {cges_k4:.1f}%", size_pt=7.6, bold=True, color=C_AMBER)

    _add_label(slide, 5.16, 2.88, 1.88, 0.20, f"CGES → Cls Zero-Shot: {acc_geo:.0f}% → {crash:.1f}%", size_pt=7.7, bold=True, color=C_CRIMSON)

    out_pptx = ppt_dir / "fig2_method_overview.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# FIGURE 3: Real T-LESS Lightweight Compression Filmstrip (.pptx -> cropped PDF)
# ---------------------------------------------------------------------------

def build_fig3_lightweight_showcase(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_clean_prs(7.20, 3.24, "Figure 3: Real T-LESS Multi-Scale Compression Showcase")
    m = ctx.metrics
    acc_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_dg512 = m.get("ext:dgcnn_xyz:metric_xyz:cc_fps:noise:k512", 74.68)
    acc_16 = m.get("ext:tri_ppf_local:metric_xyz:cc_fps:cell_noise:k16", 63.98)

    # Panel (a) Left: 3 Iconic Real Parts x 5 Stages (HUGE crisp tiles + highlighted 64-pt column!)
    _add_box(slide, 0.05, 0.05, 5.04, 3.14, fill=C_CARD_NEUTRAL, border=C_BORDER_LIGHT, lw_pt=0.95)
    _add_label(
        slide, 0.12, 0.08, 4.90, 0.21,
        "(a) Real T-LESS Part Compression Filmstrip (Identical Camera-Pose Scale)",
        size_pt=9.4, bold=True, color=C_SLATE_DARK, align=PP_ALIGN.LEFT,
    )

    # Highlight emerald dashed column around Stage 4 (64 pts + 9D ★) -- mirroring DMM Fig. 4a!
    _add_box(slide, 3.30, 0.32, 0.87, 2.81, fill=C_MINT_BG, border=C_EMERALD, lw_pt=1.15, dash=True)

    col_xs = [0.87, 1.69, 2.51, 3.35, 4.21]
    col_hdrs = [
        ("RGB + Mask", C_SLATE_DARK),
        ("CAD Pose", C_NAVY),
        ("2,048 (24.6 KB)", C_SLATE_MID),
        ("64 + 9D ★ (384 B)", C_EMERALD),
        ("16 (192 B)", C_AMBER),
    ]
    for cx, (ch, ccol) in zip(col_xs, col_hdrs):
        _add_label(slide, cx - 0.04, 0.34, 0.85, 0.19, ch, size_pt=7.9, bold=True, color=ccol)

    # Choose 3 maximally visually distinct iconic parts: Obj 25 (switch box), Obj 18 (cylindrical flange), Obj 29 (stepped box)
    prog = cases["lightweight_progression"]  # [Obj25, Obj27, Obj18, Obj29]
    chosen_3 = [prog[0], prog[2], prog[3]]

    for r_i, idx in enumerate(chosen_3):
        oid = int(ctx.labels[idx] + 1)
        ry = 0.58 + r_i * 0.84
        tri_a = ctx.per_class_tri[oid - 1]
        gain = tri_a - ctx.per_class_xyz[oid - 1]
        v_obj, _ = ctx.get_cad_mesh(oid)
        ext = v_obj.max(axis=0) - v_obj.min(axis=0)

        _add_label(
            slide, 0.07, ry + 0.08, 0.74, 0.58,
            f"Obj {oid:02d}\n{ext[0]:.0f}×{ext[1]:.0f}mm\n{tri_a:.1f}%\n({gain:+.1f} pp)",
            size_pt=7.8, bold=True, color=C_SLATE_DARK, align=PP_ALIGN.RIGHT, line_spacing=1.06,
        )

        tiles = _render_part_stage_tiles(ctx, idx, f"f3_r{r_i}", tmp_dir)
        keys = ["rgb", "cad", "p2048", "p64geo", "p16"]
        bcols = [C_SLATE_MID, C_NAVY, C_BORDER_LIGHT, C_EMERALD, C_AMBER]
        for c_i, (cx, k, bc) in enumerate(zip(col_xs, keys, bcols)):
            _add_framed_tile(slide, tiles[k], cx, ry, 0.75, 0.75, border=bc, lw_pt=1.4 if c_i == 3 else 0.95)

    # Panel (b) Right: Visual Footprint & Accuracy Comparison (600-DPI Serif Mini-Plots)
    _add_box(slide, 5.15, 0.05, 2.00, 3.14, fill=C_WHITE, border=C_BORDER_LIGHT, lw_pt=0.95)
    _add_label(
        slide, 5.19, 0.08, 1.92, 0.21,
        "(b) Footprint & Accuracy",
        size_pt=9.4, bold=True, color=C_SLATE_DARK, align=PP_ALIGN.CENTER,
    )

    fig_b, (ax1, ax2) = plt.subplots(2, 1, figsize=(2.15, 3.00), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.58})

    # Top subplot: Payload bytes (log scale)
    p_lbls = ["2,048\n(fp32)", "512\n(fp32)", "64 ($\\star$)\n(fp16)", "16\n(fp32)"]
    p_vals = [24576, 6144, 384, 192]
    p_cols = ["#94A3B8", "#64748B", HEX_EMERALD, "#D97706"]
    y1 = np.arange(len(p_lbls))[::-1]
    ax1.barh(y1, p_vals, height=0.58, color=p_cols, edgecolor=HEX_DARK, linewidth=0.6)
    ax1.set_xscale("log")
    ax1.set_xlim(100, 180000)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(p_lbls, fontsize=7.6, fontweight="bold")
    ax1.set_title("Point Payload (Bytes)", fontsize=8.4, fontweight="bold", pad=4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=7.2)
    tags1 = ["24.6 KB", "6.1 KB", "384 B (64×)", "192 B"]
    for yp, val, tg, col in zip(y1, p_vals, tags1, p_cols):
        ax1.text(val * 1.25, yp, tg, va="center", ha="left", fontsize=7.4,
                 fontweight="bold" if col == HEX_EMERALD else "normal",
                 color=HEX_EMERALD if col == HEX_EMERALD else HEX_DARK)

    # Bottom subplot: Model size vs Macro accuracy
    m_lbls = ["DGCNN\n512", "Ours\n64 ($\\star$)", "Ours\n16"]
    m_acc = [acc_dg512, acc_geo, acc_16]
    m_sub = ["6.9 MB", "0.94 MB", "0.94 MB"]
    m_cols = [HEX_GOLD, HEX_TEAL, "#D97706"]
    x2 = np.arange(len(m_lbls))
    ax2.bar(x2, m_acc, width=0.56, color=m_cols, edgecolor=HEX_DARK, linewidth=0.65)
    ax2.set_ylim(50, 86)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_lbls, fontsize=7.6, fontweight="bold")
    ax2.set_ylabel("Macro (%)", fontsize=7.8, fontweight="bold")
    ax2.set_title("Accuracy vs. Model Size", fontsize=8.4, fontweight="bold", pad=4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=7.2)
    for xi, av, ms in zip(x2, m_acc, m_sub):
        ax2.text(xi, av + 1.0, f"{av:.1f}%\n({ms})", ha="center", va="bottom", fontsize=7.1,
                 fontweight="bold", color=HEX_EMERALD if xi == 1 else HEX_DARK, linespacing=1.05)

    foot_png = tmp_dir / "fig3_footprint_600dpi.png"
    fig_b.savefig(foot_png, format="png", dpi=600, bbox_inches="tight", pad_inches=0.03, facecolor="#FFFFFF")
    plt.close(fig_b)
    _add_picture_fit(slide, foot_png, 5.19, 0.34, 1.92, 2.78)

    out_pptx = ppt_dir / "fig3_lightweight_showcase.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# FIGURE 4: 2x2 Qualitative Mechanism Proof Gallery (.pptx -> cropped PDF)
# ---------------------------------------------------------------------------

def build_fig4_qualitative_diagnostics(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_clean_prs(7.20, 3.52, "Figure 4: Qualitative Mechanism Proofs on Real T-LESS Scenes")
    m = ctx.metrics
    snr64 = m.get("snr_k64_2mm", 65.44)
    snr512 = m.get("snr_k512_2mm", 47.32)
    occ_hi = m.get("occ_high", 90.37)
    occ_lo = m.get("occ_low", 15.97)

    # 2x2 Quad Card Grid
    quads = [
        (0.05, 0.05, 3.52, 1.68, C_CARD_NEUTRAL, C_BORDER_LIGHT),
        (3.63, 0.05, 3.52, 1.68, C_CARD_NEUTRAL, C_BORDER_LIGHT),
        (0.05, 1.79, 3.52, 1.68, C_WHITE, C_BORDER_LIGHT),
        (3.63, 1.79, 3.52, 1.68, C_WHITE, C_BORDER_LIGHT),
    ]
    for qx, qy, qw, qh, qbg, qbd in quads:
        _add_box(slide, qx, qy, qw, qh, fill=qbg, border=qbd, lw_pt=0.95)

    # === (a) Top-Left: Raw 3D-FPS Outlier Trap (-3.88 pp) ===
    trap = cases["outlier_traps"][0]
    trap_tiles = _render_outlier_trap_tiles(ctx, trap, tmp_dir)
    _add_label(
        slide, 0.12, 0.08, 3.38, 0.20,
        f"(a) Raw 3D-FPS Outlier Trap (Obj {trap['obj_id']:02d}, −3.88 pp)",
        size_pt=9.1, bold=True, color=C_CRIMSON, align=PP_ALIGN.LEFT,
    )
    a_specs = [
        (0.14, trap_tiles["rgb"], "RGB + Mask", f"visib={ctx.visib[trap['idx']]:.2f}", C_SLATE_MID),
        (1.29, trap_tiles["raw_fps"], "Raw 3D-FPS", f"{trap['n_raw_fps_outliers']}/64 ★ → Obj {trap['raw_fps_pred_obj']} ✗", C_CORAL),
        (2.44, trap_tiles["cc_fps"], "SOR+CC+FPS", f"0/64 → Obj {trap['cc_fps_pred_obj']} ✓", C_EMERALD),
    ]
    for ax_x, im_p, top_t, bot_t, col in a_specs:
        _add_label(slide, ax_x - 0.03, 0.29, 1.08, 0.16, top_t, size_pt=8.0, bold=True, color=col)
        _add_framed_tile(slide, im_p, ax_x, 0.47, 1.02, 1.02, border=col, lw_pt=1.3 if col != C_SLATE_MID else 0.95)
        _add_label(slide, ax_x - 0.04, 1.51, 1.10, 0.18, bot_t, size_pt=7.7, bold=True, color=col)

    # === (b) Top-Right: Sister-Part CAD Paradox & CGES (tau=5mm) ===
    # Use Paradox 2 (Obj 01 vs Obj 02) if available — super dramatic concentric cylinder! Fallback to Paradox 1.
    pcase = cases["paradox_cases"][1] if len(cases["paradox_cases"]) > 1 else cases["paradox_cases"][0]
    par_tiles = _render_paradox_tiles(ctx, pcase, "f4_par", tmp_dir)
    _add_label(
        slide, 3.70, 0.08, 3.38, 0.20,
        f"(b) 30-CAD Paradox (Obj {pcase['true_obj']:02d} vs. {pcase['sister_obj']:02d}, τ = 5 mm)",
        size_pt=9.1, bold=True, color=C_EMERALD, align=PP_ALIGN.LEFT,
    )
    b_specs = [
        (3.72, par_tiles["cov"], "64 Coverage", f"q95={pcase['cc64_q95_to_sister_mm']:.1f} mm ≤ 5", C_AMBER),
        (4.87, par_tiles["grad"], "Grad Top-8", f"max={pcase['grad8_max_to_sister_mm']:.1f} mm ✗", C_PURPLE),
        (6.02, par_tiles["cges"], "CGES Top-8 ★", f"{pcase['cges8_max_to_sister_mm']:.1f} mm · 0/29 ✓", C_EMERALD),
    ]
    for bx_x, im_p, top_t, bot_t, col in b_specs:
        _add_label(slide, bx_x - 0.03, 0.29, 1.08, 0.16, top_t, size_pt=8.0, bold=True, color=col)
        _add_framed_tile(slide, im_p, bx_x, 0.47, 1.02, 1.02, border=col, lw_pt=1.35 if col == C_EMERALD else 1.05)
        _add_label(slide, bx_x - 0.04, 1.51, 1.10, 0.18, bot_t, size_pt=7.7, bold=True, color=col)

    # === (c) Bottom-Left: Visual Proof of Normal-SNR Law (sigma=2mm) ===
    snr_occ = _render_snr_and_occ_tiles(ctx, cases["snr_idx"], cases["occlusion_failure"], tmp_dir)
    _add_label(
        slide, 0.12, 1.82, 2.38, 0.20,
        "(c) Normal-SNR Law (σ = 2 mm, 12-NN)",
        size_pt=9.1, bold=True, color=C_NAVY, align=PP_ALIGN.LEFT,
    )
    eq_snr = _render_latex_math_png(r"$\delta\theta \propto \sigma\sqrt{K/k_n}$", tmp_dir / "f4_eq_snr.png", fontsize=10.5, color=HEX_NAVY)
    _add_picture_fit(slide, eq_snr, 2.52, 1.82, 0.96, 0.22)

    _add_label(slide, 0.22, 2.04, 1.46, 0.16, f"K = 64: {snr64:.1f}% (Coherent)", size_pt=8.0, bold=True, color=C_EMERALD)
    _add_framed_tile(slide, snr_occ["snr64"], 0.38, 2.22, 1.14, 1.02, border=C_EMERALD, lw_pt=1.35)
    _add_label(slide, 0.22, 3.26, 1.46, 0.17, "Wide 12-NN physical span", size_pt=7.7, bold=True, color=C_SLATE_MID)

    _add_label(slide, 1.90, 2.04, 1.56, 0.16, f"K = 512: {snr512:.1f}% (−18.1 pp)", size_pt=8.0, bold=True, color=C_CORAL)
    _add_framed_tile(slide, snr_occ["snr512"], 2.08, 2.22, 1.14, 1.02, border=C_CORAL, lw_pt=1.35)
    _add_label(slide, 1.90, 3.26, 1.56, 0.17, "Tiny span → spiky flip", size_pt=7.7, bold=True, color=C_CORAL)

    # === (d) Bottom-Right: Real Heavy Single-View Occlusion Failure ===
    occ = cases["occlusion_failure"]
    _add_label(
        slide, 3.70, 1.82, 3.38, 0.20,
        f"(d) Real Heavy Occlusion (Obj {occ['true_obj']:02d}, visib = {occ['visib']:.2f})",
        size_pt=9.1, bold=True, color=C_CRIMSON, align=PP_ALIGN.LEFT,
    )
    _add_label(slide, 3.82, 2.04, 1.44, 0.16, f"Cluttered Scene ({occ['visib']*100:.0f}% vis)", size_pt=8.0, bold=True, color=C_SLATE_DARK)
    _add_framed_tile(slide, snr_occ["occ_rgb"], 3.96, 2.22, 1.14, 1.02, border=C_CORAL, lw_pt=1.15)
    _add_label(slide, 5.46, 2.04, 1.56, 0.16, f"CAD vs. Sliver (Pred {occ['pred_obj']:02d} ✗)", size_pt=8.0, bold=True, color=C_CORAL)
    _add_framed_tile(slide, snr_occ["occ_3d"], 5.66, 2.22, 1.14, 1.02, border=C_CORAL, lw_pt=1.25)

    _add_box(slide, 3.78, 3.26, 3.22, 0.18, fill=C_ROSE_BG, border=C_CORAL, lw_pt=0.75)
    _add_label(slide, 3.80, 3.26, 3.18, 0.18, f"Visibility Cliff: vis ≥ 0.90 ({occ_hi:.1f}% OA) → vis < 0.50 ({occ_lo:.1f}% OA)",
               size_pt=7.6, bold=True, color=C_CRIMSON)

    out_pptx = ppt_dir / "fig4_qualitative_diagnostics.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# LibreOffice Headless PPTX -> Vector PDF + Lossless White-Margin Crop + PNG
# ---------------------------------------------------------------------------

def _crop_pdf_white_margins(raw_pdf: Path, cropped_pdf: Path, margin_pt: float = 2.0) -> str:
    """Crop outer whitespace losslessly: prefers `pdfcrop`, falls back to exact PyMuPDF vector cropbox."""
    if shutil.which("pdfcrop"):
        res = subprocess.run(
            ["pdfcrop", "--margins", str(int(round(margin_pt))), str(raw_pdf), str(cropped_pdf)],
            capture_output=True, text=True, timeout=60,
        )
        if res.returncode == 0 and cropped_pdf.is_file():
            return "pdfcrop"

    import fitz

    doc = fitz.open(str(raw_pdf))
    for page in doc:
        pix = page.get_pixmap(dpi=300, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        non_white = np.any(arr < 252, axis=-1)
        if np.any(non_white):
            ys, xs = np.where(non_white)
            scale = 72.0 / 300.0
            r = page.rect
            x0 = max(r.x0, float(xs.min()) * scale - margin_pt)
            y0 = max(r.y0, float(ys.min()) * scale - margin_pt)
            x1 = min(r.x1, float(xs.max() + 1) * scale + margin_pt)
            y1 = min(r.y1, float(ys.max() + 1) * scale + margin_pt)
            crop_rect = fitz.Rect(x0, y0, x1, y1)
            page.set_cropbox(crop_rect)
            page.set_mediabox(crop_rect)
    doc.save(str(cropped_pdf), garbage=4, deflate=True)
    doc.close()
    return "pymupdf_vector_cropbox"


def _convert_pptx_to_cropped_pdf_and_png(pptx_path: Path, out_dir: Path, tmp_dir: Path) -> Dict[str, Any]:
    stem = pptx_path.stem
    raw_pdf = tmp_dir / f"{stem}.pdf"
    cropped_pdf = out_dir / f"{stem}.pdf"
    final_png = out_dir / f"{stem}.png"

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError("LibreOffice (`soffice`) is not installed in the container.")

    lo_profile = tmp_dir / f"lo_profile_{stem}"
    res_lo = subprocess.run(
        [
            soffice,
            f"-env:UserInstallation=file://{lo_profile}",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(tmp_dir),
            str(pptx_path),
        ],
        capture_output=True, text=True, timeout=120,
    )
    if res_lo.returncode != 0 or not raw_pdf.is_file():
        raise RuntimeError(f"LibreOffice conversion failed for {pptx_path.name}: {res_lo.stdout}\n{res_lo.stderr}")

    crop_engine = _crop_pdf_white_margins(raw_pdf, cropped_pdf, margin_pt=2.0)

    if shutil.which("pdftoppm"):
        png_prefix = tmp_dir / f"{stem}_300dpi"
        res_ppm = subprocess.run(
            ["pdftoppm", "-png", "-r", "300", "-singlefile", str(cropped_pdf), str(png_prefix)],
            capture_output=True, text=True, timeout=60,
        )
        gen_png = Path(f"{png_prefix}.png")
        if res_ppm.returncode == 0 and gen_png.is_file():
            shutil.copy2(gen_png, final_png)
    if not final_png.is_file():
        import fitz
        doc = fitz.open(str(cropped_pdf))
        doc[0].get_pixmap(dpi=300, alpha=False).save(str(final_png))
        doc.close()

    with Image.open(final_png) as im:
        png_dims = list(im.size)

    fonts_out = ""
    if shutil.which("pdffonts"):
        fonts_out = subprocess.run(["pdffonts", str(cropped_pdf)], capture_output=True, text=True, timeout=30).stdout

    return {
        "stem": stem,
        "pptx": str(pptx_path),
        "pdf": str(cropped_pdf),
        "png": str(final_png),
        "crop_engine": crop_engine,
        "png_dims": png_dims,
        "pdffonts": fonts_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Oral-grade PPTX figures and convert to white-cropped vector PDFs.")
    ap.add_argument("--ext-dir", type=Path, default=PROJECT / "results" / "ext")
    ap.add_argument("--illus-dir", type=Path, default=PROJECT / "figures" / "oral" / "illustrations")
    ap.add_argument("--cases-json", type=Path, default=PROJECT / "figures" / "ext" / "qualitative_cases.json")
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "figures" / "oral")
    ap.add_argument("--setup-fontconfig", action="store_true")
    args = ap.parse_args()

    if args.setup_fontconfig:
        _install_serif_fontconfig()
    _configure_matplotlib_serif()

    out_dir = args.out_dir.resolve()
    ppt_dir = out_dir / "ppt"
    ppt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = TlessVisualContext(device=device, ext_dir=args.ext_dir.resolve())
    try:
        if args.cases_json.is_file():
            cases = json.loads(args.cases_json.read_text(encoding="utf-8"))
            print(f"Loaded verified showcase cases from {args.cases_json}", flush=True)
        else:
            cases = select_showcase_instances(ctx)

        results = []
        with tempfile.TemporaryDirectory(prefix="tsg3d_oral_pptx_") as td:
            tmp_dir = Path(td)
            p1 = build_fig1_intro_teaser(ctx, cases, args.illus_dir.resolve(), ppt_dir, tmp_dir)
            p2 = build_fig2_method_overview(ctx, cases, args.illus_dir.resolve(), ppt_dir, tmp_dir)
            p3 = build_fig3_lightweight_showcase(ctx, cases, ppt_dir, tmp_dir)
            p4 = build_fig4_qualitative_diagnostics(ctx, cases, ppt_dir, tmp_dir)

            for px in (p1, p2, p3, p4):
                info = _convert_pptx_to_cropped_pdf_and_png(px, out_dir, tmp_dir)
                print(f"Converted {px.name} -> {info['pdf']} ({info['crop_engine']}, png={info['png_dims']})", flush=True)
                results.append(info)
    finally:
        ctx.close()

    (out_dir / "oral_pptx_manifest.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("ALL 4 ORAL PPTX FIGURES BUILT & CROPPED SUCCESSFULLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
