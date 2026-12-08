"""Build original, airy, CVPR/NeurIPS Oral-grade PowerPoint (.pptx) figures for TSG-3D
and convert via LibreOffice (`soffice --headless --convert-to pdf`) + lossless
white-margin cropping to publication-ready vector PDFs and 300-DPI PNG previews.

Design Philosophy (distilled directly from VGGT [CVPR'25 Best Paper], VAR [NeurIPS'24
Best Paper], 1000-Layer SSL RL [NeurIPS'25], BrickGPT [ICCV'25], and ViT Registers [ICLR'24]):
  - Open pure-white canvas with soft whisper-pastel grouping washes (ZERO dark header bars,
    ZERO nested box cages, ZERO chunky block chevrons)
  - Fresh, luminous "Nordic Sky & Mint" palette: Sky-Cerulean (#3B82F6), Fresh Mint-Teal
    (#0EA5A0), Luminous Coral-Peach (#EE6C4D), Soft Periwinkle (#7B6CF6), Honey-Gold (#E6A229)
  - Refined 0.75-pt hairline connectors with crisp sleek vector arrowheads
  - Transparent-background STIX equations seamlessly floating on pastel washes
  - Uniform visual density across every region at exact 1:1 print width (7.20 in)

Generates 4 bespoke visual figures (`figures/oral/ppt/*.pptx` -> `figures/oral/*.{pdf,png}`):
  1. `fig1_intro_teaser`         -- Borderless hero 3D panorama + 4-level real-part ladder strip
  2. `fig2_method_overview`      -- 4-stream open-canvas pastel flow (Coverage -> 9D -> EdgeConv -> CGES)
  3. `fig3_lightweight_showcase` -- Borderless museum gallery (3 parts x 5 scales) + open-spine bars
  4. `fig4_qualitative_diagnostics` -- Clean hairline-divided 2x2 visual proof quad
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from scipy.ndimage import label as nd_label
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
from me2503_gp.ext.selectors import build_projection_u, build_scale_free_p, extract_uv_rays

# ---------------------------------------------------------------------------
# Fresh Luminous "Nordic Sky & Mint" Editorial Palette
# ---------------------------------------------------------------------------
SERIF_FONT = "TeX Gyre Termes"
MATH_FONT = "STIXGeneral"

# Foreground accents (luminous, crisp, never muddy)
C_INK = RGBColor(0x23, 0x30, 0x42)        # Cool refined charcoal for titles
C_SLATE = RGBColor(0x52, 0x62, 0x77)      # Soft slate for subtitles & arrows
C_MUTED = RGBColor(0x7B, 0x8B, 0x9E)      # Subtle muted annotations
C_DIVIDER = RGBColor(0xE2, 0xE8, 0xF0)    # Whisper silver hairline

C_SKY = RGBColor(0x25, 0x63, 0xEB)        # Clear Cerulean Sky
C_SKY_MID = RGBColor(0x60, 0xA5, 0xFA)
C_SKY_WASH = RGBColor(0xF1, 0xF7, 0xFF)   # Whisper Sky grouping wash
C_SKY_PILL = RGBColor(0xDC, 0xEC, 0xFE)

C_MINT = RGBColor(0x0D, 0x94, 0x88)       # Fresh Ocean-Mint (Hero)
C_MINT_BRIGHT = RGBColor(0x14, 0xB8, 0xA6)
C_MINT_WASH = RGBColor(0xEC, 0xFC, 0xF9)  # Whisper Mint grouping wash
C_MINT_PILL = RGBColor(0xD1, 0xFA, 0xF2)

C_LAV = RGBColor(0x6D, 0x5B, 0xE8)        # Soft Periwinkle-Lavender
C_LAV_WASH = RGBColor(0xF4, 0xF2, 0xFF)
C_LAV_PILL = RGBColor(0xE4, 0xDF, 0xFF)

C_PEACH = RGBColor(0xE0, 0x5A, 0x47)      # Fresh Luminous Coral-Peach
C_PEACH_WASH = RGBColor(0xFF, 0xF5, 0xF2)
C_PEACH_PILL = RGBColor(0xFE, 0xE2, 0xDC)

C_HONEY = RGBColor(0xC9, 0x82, 0x12)      # Warm Honey-Amber
C_HONEY_WASH = RGBColor(0xFF, 0xFA, 0xEB)
C_HONEY_PILL = RGBColor(0xFE, 0xF0, 0xC7)

C_MIST = RGBColor(0xF6, 0xF8, 0xFB)       # Neutral cool mist
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEX_INK = "#233042"
HEX_SLATE = "#526277"
HEX_SKY = "#2563EB"
HEX_SKY_LIGHT = "#60A5FA"
HEX_MINT = "#0D9488"
HEX_MINT_BRIGHT = "#14B8A6"
HEX_PEACH = "#E05A47"
HEX_PEACH_LIGHT = "#F48B7B"
HEX_HONEY = "#D98A1B"
HEX_LAV = "#6D5BE8"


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

    avail = {f.name for f in font_manager.fontManager.ttflist}
    pref = ["TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "Times New Roman", "DejaVu Serif"]
    chosen = [n for n in pref if n in avail] or ["serif"]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": chosen,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#94A3B8",
            "axes.labelcolor": HEX_INK,
            "text.color": HEX_INK,
            "xtick.color": HEX_SLATE,
            "ytick.color": HEX_SLATE,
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
# Airy Editorial PPTX Primitives (Hairline Arrows, Wash Zones, Transparent Math)
# ---------------------------------------------------------------------------

def _trim_white_to_rgba(src: Path, dst: Path, thresh: int = 247, pad_px: int = 8, make_transparent: bool = False) -> Path:
    im = Image.open(src).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8).copy()
    rgb = arr[..., :3]
    non_white = np.any(rgb < thresh, axis=-1)
    if np.any(non_white):
        ys, xs = np.where(non_white)
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(arr.shape[0], int(ys.max()) + 1 + pad_px)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(arr.shape[1], int(xs.max()) + 1 + pad_px)
        arr = arr[y0:y1, x0:x1]
    if make_transparent:
        # Exterior border flood-fill alpha feathering:
        # Dissolves pure-white studio backdrop & soft outer halo seamlessly onto pastel washes
        # while keeping interior frosted-glass specular highlights 100% crisp and opaque!
        lum = arr[..., :3].astype(np.float32).min(axis=-1)
        near_white = lum >= 240.0
        labeled, _ = nd_label(near_white)
        border_ids = set(np.unique(labeled[0, :]).tolist())
        border_ids.update(np.unique(labeled[-1, :]).tolist())
        border_ids.update(np.unique(labeled[:, 0]).tolist())
        border_ids.update(np.unique(labeled[:, -1]).tolist())
        border_ids.discard(0)
        if border_ids:
            ext_mask = np.isin(labeled, list(border_ids))
            alpha = np.ones_like(lum, dtype=np.float32)
            alpha[ext_mask] = np.clip((252.0 - lum[ext_mask]) / 12.0, 0.0, 1.0)
            arr[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="RGBA").save(dst, format="PNG")
    return dst


def _add_picture_fit(slide: Any, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> Tuple[float, float, float, float]:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / max(ih, 1)
    if aspect >= max_w / max(max_h, 1e-6):
        w, h = max_w, max_w / aspect
    else:
        h, w = max_h, max_h * aspect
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
    for tag, tf_name in (("a:latin", font_name), ("a:cs", font_name), ("a:sym", MATH_FONT)):
        el = OxmlElement(tag)
        el.set("typeface", tf_name)
        rPr.append(el)


def _strip_shape_shadow(shp: Any) -> None:
    """Disable PowerPoint/LibreOffice default theme drop-shadows for crisp flat vector output."""
    shp.shadow.inherit = False
    el = shp._element
    for eff_ref in el.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/main}effectRef"):
        eff_ref.set("idx", "0")
    spPr = getattr(el, "spPr", None)
    if spPr is not None:
        for old in spPr.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}effectLst"):
            spPr.remove(old)
        spPr.append(OxmlElement("a:effectLst"))


def _new_open_canvas(width_in: float, height_in: float, title: str) -> Tuple[Presentation, Any]:
    prs = Presentation()
    prs.slide_width = Inches(width_in)
    prs.slide_height = Inches(height_in)
    prs.core_properties.author = "ME2503 TSG-3D Authors"
    prs.core_properties.title = title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(width_in), Inches(height_in))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE
    bg.line.fill.background()
    _strip_shape_shadow(bg)
    return prs, slide


def _add_wash(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: Optional[RGBColor] = C_MIST,
    border: Optional[RGBColor] = None,
    lw_pt: float = 0.0,
    rounded: bool = True,
    radius_adj: float = 0.055,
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
    _strip_shape_shadow(shp)
    return shp


def _add_hairline_connector(
    slide: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: RGBColor = C_SLATE,
    lw_pt: float = 0.85,
    arrow_end: bool = True,
    dash: bool = False,
) -> Any:
    """Crisp editorial hairline line/arrow (matching VGGT Fig. 2 & 1000-Layer RL Fig. 2)."""
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
    conn.line.color.rgb = color
    conn.line.width = Pt(lw_pt)
    if dash:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    _strip_shape_shadow(conn)
    if arrow_end:
        ln = conn.line._get_or_add_ln()
        tail = OxmlElement("a:tailEnd")
        tail.set("type", "triangle")
        tail.set("w", "sm")
        tail.set("len", "med")
        ln.append(tail)
    return conn


def _add_label(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    size_pt: float = 8.4,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_INK,
    align: PP_ALIGN = PP_ALIGN.CENTER,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    line_spacing: float = 1.06,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(1.0)
    tf.margin_top = tf.margin_bottom = Pt(0.4)
    tf.vertical_anchor = valign
    parts = text.split("\n")
    for idx_p, part in enumerate(parts):
        p = tf.paragraphs[0] if idx_p == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if part:
            r = p.add_run()
            r.text = part
            _set_run_font_xml(r, SERIF_FONT, size_pt, bold, italic, color)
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
    color: RGBColor = C_INK,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0.2)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r1 = p.add_run()
    r1.text = base_ch
    _set_run_font_xml(r1, SERIF_FONT, size_pt, True, True, color)
    r2 = p.add_run()
    r2.text = sub_ch
    _set_run_font_xml(r2, SERIF_FONT, size_pt * 0.76, True, True, color)
    r2._r.get_or_add_rPr().set("baseline", "-25000")
    return tb


def _add_clean_tile(
    slide: Any,
    img_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    border: Optional[RGBColor] = C_DIVIDER,
    lw_pt: float = 0.65,
    pad: float = 0.008,
    fill: Optional[RGBColor] = C_WHITE,
) -> None:
    if fill is not None or (border is not None and lw_pt > 0):
        _add_wash(slide, x - pad, y - pad, w + 2 * pad, h + 2 * pad, fill=fill, border=border, lw_pt=lw_pt, rounded=False)
    _add_picture_fit(slide, img_path, x, y, w, h)


def _render_transparent_math_png(expr: str, dst: Path, fontsize: float = 11.2, color: str = HEX_INK, dpi: int = 600) -> Path:
    """Render crisp STIX math with transparent alpha background so it floats natively on pastel washes."""
    fig = plt.figure(figsize=(4.4, 0.72))
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("none")
    ax.axis("off")
    ax.text(0.5, 0.5, expr, ha="center", va="center", fontsize=fontsize, color=color)
    raw_p = dst.with_name(dst.stem + "_raw.png")
    fig.savefig(raw_p, format="png", dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    im = Image.open(raw_p).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8)
    nz = arr[..., 3] > 8
    if np.any(nz):
        ys, xs = np.where(nz)
        arr = arr[max(0, int(ys.min()) - 3) : min(arr.shape[0], int(ys.max()) + 4),
                  max(0, int(xs.min()) - 3) : min(arr.shape[1], int(xs.max()) + 4)]
    Image.fromarray(arr, mode="RGBA").save(dst, format="PNG")
    return dst


# ---------------------------------------------------------------------------
# Fresh High-Key Nordic 600-DPI Real T-LESS Tile Renderers
# ---------------------------------------------------------------------------

def _render_square_tile(draw_fn, dst: Path, bg_hex: str = "#FFFFFF", dpi: int = 450, transparent: bool = False) -> Path:
    fig = plt.figure(figsize=(1.8, 1.8), dpi=dpi)
    if transparent:
        fig.patch.set_alpha(0.0)
    else:
        fig.patch.set_facecolor(bg_hex)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("none" if transparent else bg_hex)
    draw_fn(ax)
    fig.savefig(dst, format="png", dpi=dpi, transparent=transparent, facecolor="none" if transparent else bg_hex)
    plt.close(fig)
    return dst


def _save_rgb_tile(ctx: TlessVisualContext, idx: int, dst: Path, contour_hex: str = HEX_MINT_BRIGHT, pad_ratio: float = 0.46) -> Path:
    crop = ctx.get_rgb_mask_crop(idx, pad_ratio=pad_ratio, contour_hex=contour_hex)
    h, w = crop.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    Image.fromarray(crop[y0 : y0 + side, x0 : x0 + side]).save(dst, format="PNG")
    return dst


def _render_part_stage_tiles(ctx: TlessVisualContext, idx: int, prefix: str, tmp_dir: Path) -> Dict[str, Path]:
    v_cad_cam, f_cad = ctx.get_cad_in_camera_mm(idx)
    pts_2048 = ctx.get_points_cam_mm(idx)
    pts_512 = ctx.get_points_cam_mm(idx, ctx.cc_fps[idx])
    pts_64 = pts_512[:64]
    pts_16 = pts_512[:16]
    center = v_cad_cam.mean(axis=0)
    rad = max(float(np.linalg.norm(v_cad_cam - center[None, :], axis=1).max()),
              float(np.linalg.norm(pts_512 - center[None, :], axis=1).max()))
    basis = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)
    n64 = compute_oriented_pca_normals(pts_64, k=12, view_dir=basis[2])

    out: Dict[str, Path] = {}
    out["rgb"] = _save_rgb_tile(ctx, idx, tmp_dir / f"{prefix}_rgb.png", contour_hex=HEX_MINT_BRIGHT, pad_ratio=0.45)

    def _draw_cad(ax):
        draw_shaded_mesh(ax, v_cad_cam, f_cad, center, basis, base_hex="#7EB2E6", alpha=1.0)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["cad"] = _render_square_tile(_draw_cad, tmp_dir / f"{prefix}_cad.png", bg_hex="#F8FBFF")

    def _draw_2048(ax):
        d_raw = np.linalg.norm(pts_2048 - center[None, :], axis=1)
        draw_depth_points(ax, pts_2048[d_raw <= rad * 1.42], center, basis, size=3.4, depth_tint=("#2563EB", "#93C5FD"), alpha=0.88)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["p2048"] = _render_square_tile(_draw_2048, tmp_dir / f"{prefix}_2048.png", bg_hex="#FFFFFF")

    def _draw_64geo(ax):
        draw_shaded_mesh(ax, v_cad_cam, f_cad, center, basis, base_hex="#C7E6E4", alpha=0.18, zorder=1.5)
        draw_normals_and_edges(
            ax, pts_64, center, basis, normals=n64, normal_len_mm=max(10.5, rad * 0.25),
            normal_color=HEX_MINT, normal_lw=1.35, knn_edges=5, edge_color="#5EEAD4", edge_alpha=0.42, edge_lw=0.7,
        )
        draw_depth_points(ax, pts_64, center, basis, size=24.0, color=HEX_MINT_BRIGHT, edgecolor="#FFFFFF", linewidth=0.55, zorder=6)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["p64geo"] = _render_square_tile(_draw_64geo, tmp_dir / f"{prefix}_64geo.png", transparent=True)

    def _draw_16(ax):
        draw_shaded_mesh(ax, v_cad_cam, f_cad, center, basis, base_hex="#E2E8F0", alpha=0.18, zorder=1.5)
        draw_normals_and_edges(ax, pts_16, center, basis, normals=None, knn_edges=4, edge_color="#F59E0B", edge_alpha=0.48, edge_lw=1.0)
        draw_depth_points(ax, pts_16, center, basis, size=42.0, color="#F5B73B", edgecolor="#FFFFFF", linewidth=0.7, zorder=6)
        set_ortho_bounds(ax, rad, pad=1.14)

    out["p16"] = _render_square_tile(_draw_16, tmp_dir / f"{prefix}_16.png", bg_hex="#FFFDF7")
    return out


def _render_ladder_tiles(ctx: TlessVisualContext, idx: int, tmp_dir: Path) -> Dict[str, Path]:
    pts512 = ctx.get_points_cam_mm(idx, ctx.cc_fps[idx])
    pts64 = pts512[:64]
    c = pts512.mean(axis=0)
    r = float(np.linalg.norm(pts512 - c[None, :], axis=1).max())
    basis = make_view_basis(azim_deg=26.0, elev_deg=20.0, camera_frame=True)
    n64 = compute_oriented_pca_normals(pts64, k=12, view_dir=basis[2])
    uv64 = extract_uv_rays(ctx.xyz[idx, ctx.uv_2dfps[idx, :64]], ctx.centroids_mm[idx])
    u_norm = build_projection_u(uv64, mode="norm")
    p_sf = build_scale_free_p(ctx.xyz[idx, ctx.cc_fps[idx, :64]])

    out: Dict[str, Path] = {}

    def _d1(ax):
        ax.axhline(0, color="#E2E8F0", lw=0.8, zorder=1)
        ax.axvline(0, color="#E2E8F0", lw=0.8, zorder=1)
        ax.scatter(u_norm[:, 0], -u_norm[:, 1], s=30, c="#94A3B8", edgecolors="#FFFFFF", linewidths=0.45, zorder=5)
        set_ortho_bounds(ax, 1.05, pad=1.14)

    out["l1"] = _render_square_tile(_d1, tmp_dir / "lad_l1.png", transparent=True)

    def _d2(ax):
        ax.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor="#93C5FD", ls="--", lw=1.15, zorder=2))
        draw_depth_points(ax, p_sf, np.zeros(3), basis, size=30, depth_tint=("#3B82F6", "#93C5FD"), edgecolor="#FFFFFF", linewidth=0.45)
        set_ortho_bounds(ax, 1.05, pad=1.14)

    out["l2"] = _render_square_tile(_d2, tmp_dir / "lad_l2.png", transparent=True)

    def _d3(ax):
        draw_depth_points(ax, pts64, c, basis, size=32, depth_tint=("#6D5BE8", "#A5B4FC"), edgecolor="#FFFFFF", linewidth=0.5)
        set_ortho_bounds(ax, r, pad=1.16)

    out["l3"] = _render_square_tile(_d3, tmp_dir / "lad_l3.png", transparent=True)

    def _d4(ax):
        draw_normals_and_edges(ax, pts64, c, basis, normals=n64, normal_len_mm=r * 0.27,
                               normal_color=HEX_MINT, normal_lw=1.35, knn_edges=5, edge_color="#5EEAD4", edge_alpha=0.45)
        draw_depth_points(ax, pts64, c, basis, size=28, color=HEX_MINT_BRIGHT, edgecolor="#FFFFFF", linewidth=0.5, zorder=6)
        set_ortho_bounds(ax, r, pad=1.16)

    out["l4"] = _render_square_tile(_d4, tmp_dir / "lad_l4.png", transparent=True)
    return out


def _render_voronoi_tile(ctx: TlessVisualContext, idx: int, dst: Path) -> Path:
    pts512 = ctx.get_points_cam_mm(idx, ctx.cc_fps[idx])
    pts64 = pts512[:64]
    c = pts512.mean(axis=0)
    r = float(np.linalg.norm(pts512 - c[None, :], axis=1).max())
    basis = make_view_basis(azim_deg=26.0, elev_deg=20.0, camera_frame=True)
    _, cell_assign = cKDTree(pts64).query(pts512, k=1)

    # Fresh airy Nordic pastel Voronoi cell colors!
    pal = np.array([
        [0.37, 0.85, 0.78], [0.46, 0.73, 0.96], [0.98, 0.78, 0.42], [0.68, 0.62, 0.96],
        [0.95, 0.56, 0.48], [0.52, 0.86, 0.65], [0.56, 0.80, 0.95], [0.85, 0.68, 0.94],
    ])
    col512 = pal[cell_assign % len(pal)]
    rng = np.random.default_rng(17)
    sampled = np.empty_like(pts64)
    for ci in range(64):
        mem = np.flatnonzero(cell_assign == ci)
        sampled[ci] = pts512[int(rng.choice(mem))] if len(mem) > 0 else pts64[ci]

    def _draw(ax):
        draw_depth_points(ax, pts512, c, basis, size=14.0, color=col512, alpha=0.88, zorder=3)
        pxa, pya, _ = project_3d(pts64, c, basis)
        pxs, pys, _ = project_3d(sampled, c, basis)
        ax.add_collection(LineCollection([[[pxa[i], pya[i]], [pxs[i], pys[i]]] for i in range(64)],
                                         colors="#475569", linewidths=0.9, alpha=0.58, zorder=5))
        ax.scatter(pxa, pya, s=24, facecolors="none", edgecolors="#233042", linewidths=1.0, zorder=7)
        ax.scatter(pxs, pys, s=18, c=HEX_PEACH, edgecolors="#FFFFFF", linewidths=0.4, zorder=8)
        set_ortho_bounds(ax, r, pad=1.12)

    return _render_square_tile(_draw, dst, transparent=True)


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
    out["rgb"] = _save_rgb_tile(ctx, idx, tmp_dir / "trap_rgb.png", contour_hex=HEX_PEACH, pad_ratio=0.50)

    def _draw_raw_fps(ax):
        draw_depth_points(ax, pts_in, c, basis, size=2.4, color="#CBD5E1", alpha=0.55, zorder=2)
        is_o = ~inlier[idx_raw]
        draw_depth_points(ax, pts_all[idx_raw[~is_o]], c, basis, size=20.0, color="#64748B", edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
        draw_depth_points(ax, pts_all[idx_raw[is_o]], c, basis, size=105.0, color=HEX_PEACH, edgecolor="#FFFFFF", linewidth=0.65, marker="*", zorder=9)
        set_ortho_bounds(ax, rad, pad=1.10)

    out["raw_fps"] = _render_square_tile(_draw_raw_fps, tmp_dir / "trap_raw_fps.png", bg_hex="#FFF7F5")

    def _draw_cc_fps(ax):
        draw_depth_points(ax, pts_in, c, basis, size=2.4, color="#CCFBF1", alpha=0.60, zorder=2)
        draw_depth_points(ax, pts_all[idx_cc], c, basis, size=24.0, color=HEX_MINT_BRIGHT, edgecolor="#FFFFFF", linewidth=0.5, zorder=7)
        set_ortho_bounds(ax, rad, pad=1.10)

    out["cc_fps"] = _render_square_tile(_draw_cc_fps, tmp_dir / "trap_cc_fps.png", bg_hex="#F2FDFB")

    rad_in = float(np.linalg.norm(pts_in - c[None, :], axis=1).max())

    def _draw_cc_tight(ax):
        draw_depth_points(ax, pts_in, c, basis, size=3.5, color="#CCFBF1", alpha=0.55, zorder=2)
        draw_depth_points(ax, pts_all[idx_cc], c, basis, size=44.0, color=HEX_MINT_BRIGHT, edgecolor="#FFFFFF", linewidth=0.6, zorder=7)
        set_ortho_bounds(ax, rad_in, pad=1.12)

    out["cc_fps_tight"] = _render_square_tile(_draw_cc_tight, tmp_dir / "trap_cc_fps_tight.png", bg_hex="#F2FDFB")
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

    def _draw_cov(ax):
        draw_shaded_mesh(ax, v_t, f_t, c, basis, base_hex="#34D399", alpha=0.36, zorder=2)
        draw_shaded_mesh(ax, v_s, f_s, c, basis, base_hex="#FB7185", alpha=0.25, zorder=3)
        draw_depth_points(ax, pts64, c, basis, size=22.0, color="#3B82F6", edgecolor="#FFFFFF", linewidth=0.45, zorder=6)
        set_ortho_bounds(ax, rad, pad=1.12)

    out["cov"] = _render_square_tile(_draw_cov, tmp_dir / f"{prefix}_cov.png", bg_hex="#FFFDF5")

    def _draw_grad(ax):
        draw_shaded_mesh(ax, v_t, f_t, c, basis, base_hex="#34D399", alpha=0.30, zorder=2)
        draw_shaded_mesh(ax, v_s, f_s, c, basis, base_hex="#FB7185", alpha=0.22, zorder=3)
        draw_depth_points(ax, pts512, c, basis, size=3.0, color="#CBD5E1", alpha=0.48, zorder=4)
        draw_depth_points(ax, grad8, c, basis, size=82.0, color=HEX_LAV, edgecolor="#FFFFFF", linewidth=0.75, marker="D", zorder=8)
        set_ortho_bounds(ax, rad, pad=1.12)

    out["grad"] = _render_square_tile(_draw_grad, tmp_dir / f"{prefix}_grad.png", bg_hex="#F8F7FF")

    def _draw_cges(ax):
        draw_shaded_mesh(ax, v_t, f_t, c, basis, base_hex="#34D399", alpha=0.36, zorder=2)
        draw_shaded_mesh(ax, v_s, f_s, c, basis, base_hex="#FB7185", alpha=0.25, zorder=3)
        draw_depth_points(ax, pts512, c, basis, size=3.0, color="#CBD5E1", alpha=0.48, zorder=4)
        draw_depth_points(ax, cges8, c, basis, size=140.0, color="#F5B73B", edgecolor=HEX_INK, linewidth=0.75, marker="*", zorder=9)
        set_ortho_bounds(ax, rad, pad=1.12)

    out["cges"] = _render_square_tile(_draw_cges, tmp_dir / f"{prefix}_cges.png", bg_hex="#F2FDFB")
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
                               normal_color=HEX_MINT, normal_lw=1.45, knn_edges=0)
        draw_depth_points(ax, pts64_noisy, c_s, b_s, size=24.0, color=HEX_MINT_BRIGHT, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
        set_ortho_bounds(ax, r_s, pad=1.18)

    out["snr64"] = _render_square_tile(_draw_s64, tmp_dir / "snr_k64.png", bg_hex="#F2FDFB")

    def _draw_s512(ax):
        draw_depth_points(ax, pts512_noisy, c_s, b_s, size=3.4, color="#E2D5D2", alpha=0.58, zorder=3)
        draw_normals_and_edges(ax, pts64_noisy, c_s, b_s, normals=n512, normal_len_mm=r_s * 0.30,
                               normal_color=HEX_PEACH, normal_lw=1.45, knn_edges=0)
        draw_depth_points(ax, pts64_noisy, c_s, b_s, size=22.0, color=HEX_PEACH, edgecolor="#FFFFFF", linewidth=0.45, zorder=5)
        set_ortho_bounds(ax, r_s, pad=1.18)

    out["snr512"] = _render_square_tile(_draw_s512, tmp_dir / "snr_k512.png", bg_hex="#FFF7F5")

    occ_idx = occ_info["idx"]
    v_occ, f_occ = ctx.get_cad_in_camera_mm(occ_idx)
    pts64_occ = ctx.get_points_cam_mm(occ_idx, ctx.cc_fps[occ_idx, :64])
    c_o = v_occ.mean(axis=0)
    r_o = float(np.linalg.norm(v_occ - c_o[None, :], axis=1).max())
    b_o = make_view_basis(azim_deg=24.0, elev_deg=18.0, camera_frame=True)

    out["occ_rgb"] = _save_rgb_tile(ctx, occ_idx, tmp_dir / "occ_rgb.png", contour_hex=HEX_PEACH, pad_ratio=0.70)

    def _draw_occ(ax):
        draw_shaded_mesh(ax, v_occ, f_occ, c_o, b_o, base_hex="#93C5FD", alpha=0.25, zorder=2)
        draw_depth_points(ax, pts64_occ, c_o, b_o, size=28.0, color=HEX_PEACH, edgecolor="#FFFFFF", linewidth=0.5, zorder=6)
        set_ortho_bounds(ax, r_o, pad=1.16)

    out["occ_3d"] = _render_square_tile(_draw_occ, tmp_dir / "occ_3d.png", bg_hex="#FFF7F5")
    return out


# ---------------------------------------------------------------------------
# FIGURE 1: Borderless VGGT/VAR-Inspired Hero Panorama + 4-Level Ladder Strip
# ---------------------------------------------------------------------------

def build_fig1_intro_teaser(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    illus_dir: Path,
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_open_canvas(7.20, 3.20, "Figure 1: TSG-3D Task-Sufficient Geometry Overview")
    m = ctx.metrics
    acc_u = m.get("ext:xyz_local:u_norm:uv_2dfps:u_rot2d_noise:k64", 43.15)
    acc_sf = m.get("ext:xyz_local:scale_free_xyz:cc_fps:cell_noise:k64", 59.19)
    acc_xyz = m.get("base:xyz_local:cell_noise:k64", 71.05)
    acc_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_dg512 = m.get("ext:dgcnn_xyz:metric_xyz:cc_fps:noise:k512", 74.68)
    cges_k4 = m.get("cges_lf_k4", 88.65)

    # === TOP HALF: Open Pure-White Visual Panorama (VGGT Fig. 1 Style — ZERO Heavy Boxes!) ===
    _add_label(
        slide, 0.08, 0.04, 7.04, 0.20,
        "(a) 64× Geometric Compression & Dual Sufficiency on Cluttered Single-View Depth",
        size_pt=9.4, bold=True, color=C_INK, align=PP_ALIGN.LEFT,
    )

    # Left authentic T-LESS input anchor (real RGB+Mask + real 2,048-pt depth cloud)
    hero_tiles = _render_part_stage_tiles(ctx, cases["hero_idx"], "f1_hero", tmp_dir)
    _add_wash(slide, 0.08, 0.28, 1.12, 1.70, fill=C_SKY_WASH, border=None, radius_adj=0.07)
    _add_clean_tile(slide, hero_tiles["rgb"], 0.30, 0.33, 0.68, 0.68, border=C_DIVIDER, lw_pt=0.6)
    _add_hairline_connector(slide, 0.64, 1.03, 0.64, 1.11, color=C_SKY, lw_pt=0.8)
    _add_clean_tile(slide, hero_tiles["p2048"], 0.30, 1.13, 0.68, 0.68, border=C_DIVIDER, lw_pt=0.6)
    _add_label(slide, 0.10, 1.82, 1.08, 0.15, "Real RGB-D (24.6 KB)", size_pt=7.3, bold=True, color=C_SKY)

    # Center-Right Hero: Fresh High-Key Scandinavian 3D Illustration (tsg3d_v2_fig1_hero_g1.png)
    hero_src = illus_dir / "tsg3d_v2_fig1_hero_g1.png"
    hx, hy, hw, hh = 1.44, 0.28, 3.84, 1.60
    if hero_src.is_file():
        hero_trim = _trim_white_to_rgba(hero_src, tmp_dir / "f1_hero_v2.png", thresh=248, pad_px=6, make_transparent=False)
        hx, hy, hw, hh = _add_picture_fit(slide, hero_trim, 1.38, 0.25, 4.02, 1.60)

    # Delicate hairline arrow connecting real input -> 3D conceptual panorama (dynamically anchored!)
    _add_hairline_connector(slide, 1.22, 1.12, hx - 0.04, 1.12, color=C_SLATE, lw_pt=0.9)

    # Crisp single-line floating labels dynamically centered beneath the 3 left-to-mid stages (ZERO wrapping!)
    _add_label(slide, hx + hw * 0.12 - 0.50, 1.84, 1.00, 0.16, "2,048 Noisy Pts", size_pt=7.4, bold=True, color=C_SKY)
    _add_label(slide, hx + hw * 0.38 - 0.58, 1.84, 1.16, 0.16, "SOR+CC+FPS (64×)", size_pt=7.4, bold=True, color=C_MINT)
    _add_label(slide, hx + hw * 0.63 - 0.56, 1.84, 1.12, 0.16, "64 Pts + 9D (384 B)", size_pt=7.4, bold=True, color=C_MINT)

    # Far-Right Clean Callout Chips dynamically anchored right beside the two output switch boxes
    chip_x = max(hx + hw + 0.16, 5.46)
    chip_w = 7.12 - chip_x
    _add_hairline_connector(slide, hx + hw + 0.02, hy + hh * 0.26, chip_x - 0.03, 0.70, color=C_MINT_BRIGHT, lw_pt=0.85)
    _add_hairline_connector(slide, hx + hw + 0.02, hy + hh * 0.76, chip_x - 0.03, 1.54, color=C_PEACH, lw_pt=0.85)

    _add_wash(slide, chip_x, 0.34, chip_w, 0.72, fill=C_MINT_WASH, border=C_MINT_BRIGHT, lw_pt=0.7, radius_adj=0.08)
    _add_label(slide, chip_x + 0.06, 0.38, chip_w - 0.10, 0.19, "Recognition Suffices", size_pt=8.2, bold=True, color=C_MINT, align=PP_ALIGN.LEFT)
    _add_label(
        slide, chip_x + 0.06, 0.58, chip_w - 0.10, 0.44,
        f"{acc_geo:.1f}% Macro · 247K\n+{acc_geo - acc_dg512:.1f} pp vs. DGCNN-512",
        size_pt=7.6, bold=False, color=C_INK, align=PP_ALIGN.LEFT, line_spacing=1.12,
    )

    _add_wash(slide, chip_x, 1.18, chip_w, 0.74, fill=C_PEACH_WASH, border=C_PEACH, lw_pt=0.7, radius_adj=0.08)
    _add_label(slide, chip_x + 0.06, 1.22, chip_w - 0.10, 0.19, "Sister-CAD Paradox", size_pt=8.2, bold=True, color=C_PEACH, align=PP_ALIGN.LEFT)
    _add_label(
        slide, chip_x + 0.06, 1.42, chip_w - 0.10, 0.45,
        f"35.8% q95 Ambiguous\n4 CGES ★ → {cges_k4:.1f}% Unique",
        size_pt=7.6, bold=False, color=C_INK, align=PP_ALIGN.LEFT, line_spacing=1.12,
    )

    # === Whisper Horizontal Divider ===
    _add_hairline_connector(slide, 0.08, 2.04, 7.12, 2.04, color=C_DIVIDER, lw_pt=0.7, arrow_end=False)

    # === BOTTOM STRIP: Uniform 4-Level Geometric Information Ladder (Same Real Obj 18, K = 64) ===
    _add_label(
        slide, 0.08, 2.09, 7.04, 0.19,
        "(b) Controlled Four-Level Geometric Ladder on Identical Single-View Input (Obj 18, K = 64)",
        size_pt=9.2, bold=True, color=C_INK, align=PP_ALIGN.LEFT,
    )
    lad_tiles = _render_ladder_tiles(ctx, cases["ladder_idx"], tmp_dir)

    card_specs = [
        (0.08, C_MIST, None, 0.0, lad_tiles["l1"], "L1 · 2D Mask", f"{acc_u:.1f}%", "Zero depth (z=0)", C_SLATE),
        (1.90, C_SKY_WASH, None, 0.0, lad_tiles["l2"], "L2 · Unit 3D", f"{acc_sf:.1f}%", "Scale-free (r=1)", C_SKY),
        (3.72, C_LAV_WASH, None, 0.0, lad_tiles["l3"], "L3 · Metric 3D", f"{acc_xyz:.1f}%", "Physical mm scale", C_LAV),
        (5.54, C_MINT_WASH, C_MINT_BRIGHT, 0.85, lad_tiles["l4"], "L4 · TSG-3D", f"{acc_geo:.1f}%", "9D SO(3) · 384 B", C_MINT),
    ]
    for cx, bg_c, bd_c, lw_b, im_p, t1, t2, t3, fg_c in card_specs:
        _add_wash(slide, cx, 2.31, 1.58, 0.83, fill=bg_c, border=bd_c, lw_pt=lw_b, radius_adj=0.08)
        _add_picture_fit(slide, im_p, cx + 0.05, 2.40, 0.64, 0.64)
        _add_label(slide, cx + 0.70, 2.37, 0.85, 0.18, t1, size_pt=7.5, bold=True, color=fg_c, align=PP_ALIGN.LEFT)
        _add_label(slide, cx + 0.70, 2.57, 0.85, 0.26, t2, size_pt=11.2, bold=True, color=fg_c, align=PP_ALIGN.LEFT)
        _add_label(slide, cx + 0.70, 2.88, 0.85, 0.19, t3, size_pt=7.1, bold=False, color=C_SLATE, align=PP_ALIGN.LEFT)

    jumps = [
        (1.67, 1.89, f"+{acc_sf - acc_u:.1f}", C_SKY),
        (3.49, 3.71, f"+{acc_xyz - acc_sf:.1f}", C_LAV),
        (5.31, 5.53, f"+{acc_geo - acc_xyz:.1f}", C_MINT),
    ]
    for x0, x1, jtxt, jcol in jumps:
        _add_hairline_connector(slide, x0 + 0.02, 2.74, x1 - 0.02, 2.74, color=jcol, lw_pt=0.95)
        _add_label(slide, x0 - 0.06, 2.48, (x1 - x0) + 0.12, 0.20, jtxt, size_pt=7.3, bold=True, color=jcol)

    out_pptx = ppt_dir / "fig1_intro_teaser.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# FIGURE 2: Open-Canvas VGGT + 1000-Layer-RL Style 4-Stream Method Overview
# ---------------------------------------------------------------------------

def build_fig2_method_overview(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    illus_dir: Path,
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_open_canvas(7.20, 2.90, "Figure 2: TSG-3D End-to-End Architecture & Dual Audit")
    m = ctx.metrics
    acc_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    cges_k4 = m.get("cges_lf_k4", 88.65)
    crash = m.get("cges_cls_crash", 8.03)

    # 4 Evenly Weighted Open Pastel Zones (ZERO dark header bars, ZERO nested cages!)
    zones = [
        (0.06, 1.48, C_SKY_WASH, "1. Clean Coverage", C_SKY),
        (1.72, 2.18, C_MINT_WASH, "2. Exact SO(3) 9D Geometry", C_MINT),
        (4.08, 1.24, C_LAV_WASH, "3. Compact Net", C_LAV),
        (5.50, 1.64, C_PEACH_WASH, "4. CAD Disambiguation", C_PEACH),
    ]
    for zx, zw, zbg, ztitle, zcol in zones:
        _add_label(slide, zx, 0.04, zw, 0.20, ztitle, size_pt=8.9, bold=True, color=zcol, align=PP_ALIGN.CENTER)
        _add_wash(slide, zx, 0.26, zw, 2.58, fill=zbg, border=None, radius_adj=0.055)

    # Sleek thin hairline horizontal arrows joining the 4 streams
    for ax0, ax1, acol in ((1.55, 1.71, C_SKY), (3.91, 4.07, C_MINT), (5.33, 5.49, C_LAV)):
        _add_hairline_connector(slide, ax0, 1.54, ax1, 1.54, color=acol, lw_pt=1.0)

    # === ZONE 1: Outlier-Free Compression + Voronoi Cells ===
    trap0 = _render_outlier_trap_tiles(ctx, cases["outlier_traps"][0], tmp_dir)
    vor_tile = _render_voronoi_tile(ctx, cases["ladder_idx"], tmp_dir / "f2_voronoi_v2.png")

    _add_clean_tile(slide, trap0["rgb"], 0.14, 0.36, 0.56, 0.56, border=C_DIVIDER, lw_pt=0.6)
    _add_hairline_connector(slide, 0.72, 0.64, 0.88, 0.64, color=C_SKY, lw_pt=0.8)
    _add_clean_tile(slide, trap0["cc_fps_tight"], 0.90, 0.36, 0.56, 0.56, border=C_MINT_BRIGHT, lw_pt=0.75)
    _add_label(slide, 0.10, 0.96, 1.40, 0.28, "SOR+CC+FPS\n24.6 KB → 384 B (64×)", size_pt=7.5, bold=True, color=C_SKY, line_spacing=1.08)

    _add_hairline_connector(slide, 0.24, 1.30, 1.36, 1.30, color=C_DIVIDER, lw_pt=0.6, arrow_end=False)
    _add_picture_fit(slide, vor_tile, 0.26, 1.37, 1.08, 1.06)
    _add_label(slide, 0.10, 2.46, 1.40, 0.30, "Voronoi Cell Aug.\n64 Cells (+2.36 pp)", size_pt=7.5, bold=True, color=C_INK, line_spacing=1.08)

    # === ZONE 2: Fresh Frosted-Glass 9D Illustration + Seamless Transparent STIX Equations ===
    geo_src = illus_dir / "tsg3d_v2_fig2_9d_g1.png"
    if geo_src.is_file():
        geo_rgba = _trim_white_to_rgba(geo_src, tmp_dir / "f2_9d_v2_rgba.png", thresh=247, pad_px=4, make_transparent=True)
        gx, gy, gw, gh = _add_picture_fit(slide, geo_rgba, 1.88, 0.32, 1.86, 1.28)
        _add_label(slide, gx + gw * 0.44, gy + gh * 0.56, 0.18, 0.15, "o", size_pt=8.4, bold=True, italic=True, color=C_SKY)
        _add_sub_label(slide, gx + gw * 0.11, gy + gh * 0.43, 0.22, 0.15, "p", "i", size_pt=8.2, color=C_MINT)
        _add_sub_label(slide, gx + gw * 0.76, gy + gh * 0.38, 0.22, 0.15, "p", "j", size_pt=8.2, color=C_PEACH)
        _add_sub_label(slide, gx + gw * 0.08, gy + gh * 0.07, 0.22, 0.15, "n", "i", size_pt=8.2, color=C_MINT)
        _add_sub_label(slide, gx + gw * 0.80, gy + gh * 0.09, 0.22, 0.15, "n", "j", size_pt=8.2, color=C_MINT)

    eq1 = _render_transparent_math_png(
        r"$\mathbf{f}^{\mathrm{tri}}_{ij} = [\,r_i,\, r_j,\, d_{ij},\, \cos\alpha,\, \cos\beta,\, \cos\gamma\,]$",
        tmp_dir / "f2_eq1_v2.png", fontsize=11.0, color=HEX_INK,
    )
    eq2 = _render_transparent_math_png(
        r"$\mathbf{f}^{\mathrm{ppf}}_{ij} = [\,|n_i\!\cdot\!n_j|,\; |n_i\!\cdot\!u_{ij}|,\; |n_j\!\cdot\!u_{ij}|\,]$",
        tmp_dir / "f2_eq2_v2.png", fontsize=11.0, color=HEX_MINT,
    )
    _add_picture_fit(slide, eq1, 1.78, 1.66, 2.06, 0.34)
    _add_picture_fit(slide, eq2, 1.78, 2.04, 2.06, 0.34)
    _add_wash(slide, 1.84, 2.46, 1.94, 0.28, fill=C_MINT_PILL, border=None, radius_adj=0.22)
    _add_label(slide, 1.86, 2.46, 1.90, 0.28, "100% SO(3) Invariant · 12-NN PCA", size_pt=7.7, bold=True, color=C_MINT)

    # === ZONE 3: 1000-Layer-RL / VGGT-Inspired Airy Vertical Layer Stack + Skip Arc ===
    pills = [
        (0.38, C_MINT_PILL, C_MINT, "16-NN Graph (9D)"),
        (0.78, C_SKY_PILL, C_SKY, "EdgeConv · 32"),
        (1.18, C_SKY_PILL, C_SKY, "EdgeConv · 64"),
        (1.58, C_LAV_PILL, C_LAV, "EdgeConv · 128"),
        (1.98, C_SKY, C_WHITE, "Fuse + Pool → 30"),
    ]
    px_l, pw_l, ph_l = 4.16, 0.96, 0.27
    for idx_p, (py_l, pbg, pfg, ptxt) in enumerate(pills):
        _add_wash(slide, px_l, py_l, pw_l, ph_l, fill=pbg, border=None, radius_adj=0.20)
        _add_label(slide, px_l + 0.02, py_l, pw_l - 0.04, ph_l, ptxt, size_pt=7.4, bold=True, color=pfg)
        if idx_p < len(pills) - 1:
            _add_hairline_connector(slide, px_l + pw_l * 0.5, py_l + ph_l + 0.01, px_l + pw_l * 0.5, py_l + 0.39, color=C_SLATE, lw_pt=0.75)

    # Clean multi-scale skip connector bus along right edge (32, 64, 128 -> Fuse!)
    bus_x = 5.22
    for py_tap in (0.915, 1.315, 1.715):
        _add_hairline_connector(slide, px_l + pw_l, py_tap, bus_x, py_tap, color=C_LAV, lw_pt=0.7, arrow_end=False)
    _add_hairline_connector(slide, bus_x, 0.915, bus_x, 2.115, color=C_LAV, lw_pt=0.7, arrow_end=False)
    _add_hairline_connector(slide, bus_x, 2.115, px_l + pw_l + 0.01, 2.115, color=C_LAV, lw_pt=0.75, arrow_end=True)

    _add_label(
        slide, 4.10, 2.34, 1.20, 0.44,
        f"247K (0.94 MB)\n{acc_geo:.1f}% · 0.033 ms",
        size_pt=7.5, bold=True, color=C_LAV, line_spacing=1.10,
    )

    # === ZONE 4: Fresh Frosted CGES Cutaway + Submodular Eq + Dual Verdict Pills ===
    cges_src = illus_dir / "tsg3d_v2_fig2_cges_g1.png"
    if cges_src.is_file():
        cges_rgba = _trim_white_to_rgba(cges_src, tmp_dir / "f2_cges_v2_rgba.png", thresh=247, pad_px=4, make_transparent=True)
        _add_picture_fit(slide, cges_rgba, 5.58, 0.34, 1.48, 0.96)

    eq_c = _render_transparent_math_png(
        r"$F(E) = \left|\bigcup_{p\in E}\{h : d(p,h)>\tau\}\right|$",
        tmp_dir / "f2_eq_cges_v2.png", fontsize=10.6, color=HEX_INK,
    )
    _add_picture_fit(slide, eq_c, 5.56, 1.36, 1.52, 0.34)
    _add_label(slide, 5.54, 1.72, 1.56, 0.17, "Greedy (1 − 1/e) Exclusion", size_pt=7.3, bold=False, color=C_SLATE)

    # Side-by-side borderless dual-sufficiency verdict chips
    _add_wash(slide, 5.58, 1.95, 0.72, 0.48, fill=C_MINT_PILL, border=None, radius_adj=0.14)
    _add_label(slide, 5.59, 1.96, 0.70, 0.46, f"Classify\n64: {acc_geo:.1f}%", size_pt=7.3, bold=True, color=C_MINT)

    _add_wash(slide, 6.34, 1.95, 0.72, 0.48, fill=C_HONEY_PILL, border=None, radius_adj=0.14)
    _add_label(slide, 6.35, 1.96, 0.70, 0.46, f"Disambig.\n4★: {cges_k4:.1f}%", size_pt=7.3, bold=True, color=C_HONEY)

    _add_label(slide, 5.54, 2.48, 1.56, 0.28, f"Zero-shot clash:\n{acc_geo:.0f}% → {crash:.1f}%", size_pt=7.3, bold=True, color=C_PEACH, line_spacing=1.06)

    out_pptx = ppt_dir / "fig2_method_overview.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# FIGURE 3: Borderless VGGT/BrickGPT-Style Real Part Compression Gallery
# ---------------------------------------------------------------------------

def build_fig3_lightweight_showcase(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_open_canvas(7.20, 2.98, "Figure 3: Real T-LESS Multi-Scale Compression Gallery")
    m = ctx.metrics
    acc_geo = m.get("base:tri_ppf_local:cell_noise:k64", 76.99)
    acc_dg512 = m.get("ext:dgcnn_xyz:metric_xyz:cc_fps:noise:k512", 74.68)
    acc_16 = m.get("ext:tri_ppf_local:metric_xyz:cc_fps:cell_noise:k16", 63.98)

    _add_label(
        slide, 0.08, 0.04, 4.98, 0.20,
        "(a) Real T-LESS Compression Filmstrip (Matched Physical Scale)",
        size_pt=9.3, bold=True, color=C_INK, align=PP_ALIGN.LEFT,
    )
    _add_label(
        slide, 5.20, 0.04, 1.94, 0.20,
        "(b) Footprint & Accuracy",
        size_pt=9.3, bold=True, color=C_INK, align=PP_ALIGN.CENTER,
    )

    # Whisper vertical divider separating gallery from right metrics
    _add_hairline_connector(slide, 5.10, 0.08, 5.10, 2.90, color=C_DIVIDER, lw_pt=0.75, arrow_end=False)

    # Single airy seafoam-mint column wash on Stage 4 (64 + 9D, 384 B) — NO heavy dashed cage!
    _add_wash(slide, 3.26, 0.27, 0.87, 2.66, fill=C_MINT_WASH, border=C_MINT_BRIGHT, lw_pt=0.75, dash=True, radius_adj=0.04)

    col_xs = [0.84, 1.66, 2.48, 3.32, 4.18]
    col_hdrs = [
        ("RGB + Mask", C_SLATE),
        ("CAD Pose", C_SKY),
        ("2,048 (24.6 KB)", C_SLATE),
        ("64 + 9D (384 B)", C_MINT),
        ("16 (192 B)", C_HONEY),
    ]
    for cx, (ch, ccol) in zip(col_xs, col_hdrs):
        _add_label(slide, cx - 0.05, 0.29, 0.86, 0.18, ch, size_pt=7.8, bold=True, color=ccol)

    prog = cases["lightweight_progression"]
    chosen_3 = [prog[0], prog[2], prog[3]]
    for r_i, idx in enumerate(chosen_3):
        oid = int(ctx.labels[idx] + 1)
        ry = 0.51 + r_i * 0.81
        tri_a = ctx.per_class_tri[oid - 1]
        gain = tri_a - ctx.per_class_xyz[oid - 1]
        v_obj, _ = ctx.get_cad_mesh(oid)
        ext = v_obj.max(axis=0) - v_obj.min(axis=0)

        _add_label(
            slide, 0.04, ry + 0.08, 0.74, 0.58,
            f"Obj {oid:02d}\n{ext[0]:.0f}×{ext[1]:.0f}mm\n{tri_a:.1f}%\n({gain:+.1f} pp)",
            size_pt=7.7, bold=True, color=C_INK, align=PP_ALIGN.RIGHT, line_spacing=1.06,
        )
        tiles = _render_part_stage_tiles(ctx, idx, f"f3v2_r{r_i}", tmp_dir)
        for c_i, (cx, k) in enumerate(zip(col_xs, ["rgb", "cad", "p2048", "p64geo", "p16"])):
            bd = None if c_i == 3 else C_DIVIDER
            lw = 0.0 if c_i == 3 else 0.55
            fl = None if c_i == 3 else C_WHITE
            _add_clean_tile(slide, tiles[k], cx, ry, 0.75, 0.75, border=bd, lw_pt=lw, fill=fl)

    # Right Open-Spine Editorial Mini-Bars (VAR Fig. 3 style!)
    fig_b, (ax1, ax2) = plt.subplots(2, 1, figsize=(2.10, 2.86), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.58})
    for ax in (ax1, ax2):
        ax.set_facecolor("#F8FAFC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)

    p_lbls = ["2,048", "512", "64 (fp16)", "16"]
    p_vals = [24576, 6144, 384, 192]
    p_cols = ["#CBD5E1", "#93C5FD", HEX_MINT_BRIGHT, "#FCD34D"]
    y1 = np.arange(len(p_lbls))[::-1]
    ax1.barh(y1, p_vals, height=0.58, color=p_cols, edgecolor="none", zorder=3)
    ax1.set_xscale("log")
    ax1.set_xlim(100, 210000)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(p_lbls, fontsize=7.6, fontweight="bold", color=HEX_INK)
    ax1.set_title("Payload (Bytes, log)", fontsize=8.3, fontweight="bold", color=HEX_INK, pad=5)
    ax1.grid(axis="x", color="#FFFFFF", lw=0.9, zorder=1)
    ax1.tick_params(axis="x", labelsize=7.1)
    for yp, val, tg, col in zip(y1, p_vals, ["24.6 KB", "6.1 KB", "384 B (64×)", "192 B"], p_cols):
        ax1.text(val * 1.25, yp, tg, va="center", ha="left", fontsize=7.3,
                 fontweight="bold" if col == HEX_MINT_BRIGHT else "normal",
                 color=HEX_MINT if col == HEX_MINT_BRIGHT else HEX_SLATE)

    m_lbls = ["DGCNN\n512", "Ours\n64", "Ours\n16"]
    m_acc = [acc_dg512, acc_geo, acc_16]
    m_sub = ["6.9 MB", "0.94 MB", "0.94 MB"]
    m_cols = ["#93C5FD", HEX_MINT_BRIGHT, "#FCD34D"]
    x2 = np.arange(len(m_lbls))
    ax2.bar(x2, m_acc, width=0.55, color=m_cols, edgecolor="none", zorder=3)
    ax2.set_ylim(50, 91)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_lbls, fontsize=7.5, fontweight="bold", color=HEX_INK)
    ax2.set_ylabel("Macro (%)", fontsize=7.7, fontweight="bold", color=HEX_INK)
    ax2.set_title("Accuracy vs. Model Size", fontsize=8.3, fontweight="bold", color=HEX_INK, pad=5)
    ax2.grid(axis="y", color="#FFFFFF", lw=0.9, zorder=1)
    ax2.tick_params(axis="y", labelsize=7.1)
    for xi, av, ms in zip(x2, m_acc, m_sub):
        ax2.text(xi, av + 1.0, f"{av:.1f}%\n({ms})", ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold", color=HEX_MINT if xi == 1 else HEX_SLATE, linespacing=1.05)

    foot_png = tmp_dir / "fig3_foot_v2.png"
    fig_b.savefig(foot_png, format="png", dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="#FFFFFF")
    plt.close(fig_b)
    _add_picture_fit(slide, foot_png, 5.18, 0.28, 1.96, 2.66)

    out_pptx = ppt_dir / "fig3_lightweight_showcase.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# FIGURE 4: Borderless Cross-Hairline 2x2 Mechanism Proof Quad (ViT-Reg Style)
# ---------------------------------------------------------------------------

def build_fig4_qualitative_diagnostics(
    ctx: TlessVisualContext,
    cases: Dict[str, Any],
    ppt_dir: Path,
    tmp_dir: Path,
) -> Path:
    prs, slide = _new_open_canvas(7.20, 3.28, "Figure 4: Real-Scene Qualitative Mechanism Proofs")
    m = ctx.metrics
    snr64 = m.get("snr_k64_2mm", 65.44)
    snr512 = m.get("snr_k512_2mm", 47.32)
    occ_hi = m.get("occ_high", 90.37)
    occ_lo = m.get("occ_low", 15.97)

    # Single whisper-silver cross divider (NO 4 heavy boxes!)
    _add_hairline_connector(slide, 3.60, 0.08, 3.60, 3.20, color=C_DIVIDER, lw_pt=0.75, arrow_end=False)
    _add_hairline_connector(slide, 0.08, 1.64, 7.12, 1.64, color=C_DIVIDER, lw_pt=0.75, arrow_end=False)

    # === (a) Top-Left: Raw 3D-FPS Outlier Trap ===
    trap = cases["outlier_traps"][0]
    trap_t = _render_outlier_trap_tiles(ctx, trap, tmp_dir)
    _add_label(slide, 0.08, 0.05, 3.44, 0.19, f"(a) Raw 3D-FPS Outlier Trap (Obj {trap['obj_id']:02d}, −3.88 pp)",
               size_pt=9.0, bold=True, color=C_PEACH, align=PP_ALIGN.LEFT)
    for ax_x, im_p, t_top, t_bot, col, bd in [
        (0.10, trap_t["rgb"], "RGB + Mask", f"visib = {ctx.visib[trap['idx']]:.2f}", C_SLATE, C_DIVIDER),
        (1.26, trap_t["raw_fps"], "Raw 3D-FPS", f"{trap['n_raw_fps_outliers']}/64 spikes → Obj {trap['raw_fps_pred_obj']}", C_PEACH, C_PEACH),
        (2.42, trap_t["cc_fps"], "SOR+CC+FPS", f"0/64 → Obj {trap['cc_fps_pred_obj']} (OK)", C_MINT, C_MINT_BRIGHT),
    ]:
        _add_label(slide, ax_x - 0.03, 0.25, 1.08, 0.16, t_top, size_pt=7.9, bold=True, color=col)
        _add_clean_tile(slide, im_p, ax_x + 0.01, 0.43, 0.98, 0.98, border=bd, lw_pt=0.85 if bd != C_DIVIDER else 0.55)
        _add_label(slide, ax_x - 0.04, 1.43, 1.08, 0.16, t_bot, size_pt=7.4, bold=True, color=col)

    # === (b) Top-Right: 30-CAD Sister Paradox & CGES ===
    pcase = cases["paradox_cases"][1] if len(cases["paradox_cases"]) > 1 else cases["paradox_cases"][0]
    par_t = _render_paradox_tiles(ctx, pcase, "f4v2_par", tmp_dir)
    _add_label(slide, 3.70, 0.05, 3.42, 0.19, f"(b) 30-CAD Paradox (Obj {pcase['true_obj']:02d} vs. {pcase['sister_obj']:02d}, τ = 5 mm)",
               size_pt=9.0, bold=True, color=C_MINT, align=PP_ALIGN.LEFT)
    for bx_x, im_p, t_top, t_bot, col, bd in [
        (3.72, par_t["cov"], "64 Coverage", f"q95 = {pcase['cc64_q95_to_sister_mm']:.1f} mm ≤ 5", C_HONEY, C_HONEY),
        (4.88, par_t["grad"], "Grad Top-8", f"max = {pcase['grad8_max_to_sister_mm']:.1f} mm (Fail)", C_LAV, C_LAV),
        (6.04, par_t["cges"], "CGES Top-8", f"{pcase['cges8_max_to_sister_mm']:.1f} mm · 0/29 Amb.", C_MINT, C_MINT_BRIGHT),
    ]:
        _add_label(slide, bx_x - 0.03, 0.25, 1.08, 0.16, t_top, size_pt=7.9, bold=True, color=col)
        _add_clean_tile(slide, im_p, bx_x + 0.01, 0.43, 0.98, 0.98, border=bd, lw_pt=0.85)
        _add_label(slide, bx_x - 0.04, 1.43, 1.08, 0.16, t_bot, size_pt=7.4, bold=True, color=col)

    # === (c) Bottom-Left: Normal-SNR Law (sigma = 2 mm) ===
    snr_occ = _render_snr_and_occ_tiles(ctx, cases["snr_idx"], cases["occlusion_failure"], tmp_dir)
    _add_label(slide, 0.08, 1.70, 2.38, 0.19, "(c) Normal-SNR Law (σ = 2 mm, 12-NN)",
               size_pt=9.0, bold=True, color=C_SKY, align=PP_ALIGN.LEFT)
    eq_snr = _render_transparent_math_png(r"$\delta\theta \propto \sigma\sqrt{K/k_n}$", tmp_dir / "f4v2_eq_snr.png", fontsize=10.2, color=HEX_SKY)
    _add_picture_fit(slide, eq_snr, 2.50, 1.69, 0.96, 0.21)

    _add_label(slide, 0.22, 1.92, 1.48, 0.16, f"K = 64: {snr64:.1f}% (Coherent)", size_pt=7.9, bold=True, color=C_MINT)
    _add_clean_tile(slide, snr_occ["snr64"], 0.49, 2.10, 0.92, 0.92, border=C_MINT_BRIGHT, lw_pt=0.85)
    _add_label(slide, 0.22, 3.05, 1.48, 0.16, "Wide 12-NN physical span", size_pt=7.4, bold=False, color=C_SLATE)

    _add_label(slide, 1.90, 1.92, 1.56, 0.16, f"K = 512: {snr512:.1f}% (−18.1 pp)", size_pt=7.9, bold=True, color=C_PEACH)
    _add_clean_tile(slide, snr_occ["snr512"], 2.22, 2.10, 0.92, 0.92, border=C_PEACH, lw_pt=0.85)
    _add_label(slide, 1.90, 3.05, 1.56, 0.16, "Shrunk span → spiky flip", size_pt=7.4, bold=True, color=C_PEACH)

    # === (d) Bottom-Right: Heavy Single-View Occlusion ===
    occ = cases["occlusion_failure"]
    _add_label(slide, 3.70, 1.70, 3.42, 0.19, f"(d) Heavy Occlusion (Obj {occ['true_obj']:02d}, visib = {occ['visib']:.2f})",
               size_pt=9.0, bold=True, color=C_PEACH, align=PP_ALIGN.LEFT)
    _add_label(slide, 3.84, 1.92, 1.44, 0.16, f"Cluttered Scene ({occ['visib']*100:.0f}% vis)", size_pt=7.9, bold=True, color=C_INK)
    _add_clean_tile(slide, snr_occ["occ_rgb"], 4.10, 2.10, 0.92, 0.92, border=C_DIVIDER, lw_pt=0.65)
    _add_label(slide, 5.48, 1.92, 1.56, 0.16, f"CAD vs. Sliver (Pred {occ['pred_obj']:02d})", size_pt=7.9, bold=True, color=C_PEACH)
    _add_clean_tile(slide, snr_occ["occ_3d"], 5.80, 2.10, 0.92, 0.92, border=C_PEACH, lw_pt=0.85)

    _add_wash(slide, 3.82, 3.05, 3.16, 0.19, fill=C_PEACH_WASH, border=None, radius_adj=0.22)
    _add_label(slide, 3.84, 3.05, 3.12, 0.19, f"Visibility Cliff: vis ≥ 0.90 ({occ_hi:.1f}% OA) → vis < 0.50 ({occ_lo:.1f}% OA)",
               size_pt=7.4, bold=True, color=C_PEACH)

    out_pptx = ppt_dir / "fig4_qualitative_diagnostics.pptx"
    prs.save(str(out_pptx))
    return out_pptx


# ---------------------------------------------------------------------------
# LibreOffice Headless PPTX -> Vector PDF + Lossless White-Margin Crop + PNG
# ---------------------------------------------------------------------------

def _crop_pdf_white_margins(raw_pdf: Path, cropped_pdf: Path, margin_pt: float = 2.0) -> str:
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
            crop_rect = fitz.Rect(
                max(r.x0, float(xs.min()) * scale - margin_pt),
                max(r.y0, float(ys.min()) * scale - margin_pt),
                min(r.x1, float(xs.max() + 1) * scale + margin_pt),
                min(r.y1, float(ys.max() + 1) * scale + margin_pt),
            )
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
        raise RuntimeError("LibreOffice (`soffice`) is not installed.")

    lo_profile = tmp_dir / f"lo_profile_{stem}"
    res_lo = subprocess.run(
        [soffice, f"-env:UserInstallation=file://{lo_profile}", "--headless", "--convert-to", "pdf", "--outdir", str(tmp_dir), str(pptx_path)],
        capture_output=True, text=True, timeout=120,
    )
    if res_lo.returncode != 0 or not raw_pdf.is_file():
        raise RuntimeError(f"LibreOffice conversion failed for {pptx_path.name}: {res_lo.stdout}\n{res_lo.stderr}")

    crop_engine = _crop_pdf_white_margins(raw_pdf, cropped_pdf, margin_pt=2.0)

    if shutil.which("pdftoppm"):
        png_prefix = tmp_dir / f"{stem}_300dpi"
        res_ppm = subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(cropped_pdf), str(png_prefix)],
                                 capture_output=True, text=True, timeout=60)
        if res_ppm.returncode == 0 and Path(f"{png_prefix}.png").is_file():
            shutil.copy2(Path(f"{png_prefix}.png"), final_png)
    if not final_png.is_file():
        import fitz
        doc = fitz.open(str(cropped_pdf))
        doc[0].get_pixmap(dpi=300, alpha=False).save(str(final_png))
        doc.close()

    with Image.open(final_png) as im:
        png_dims = list(im.size)

    fonts_out = subprocess.run(["pdffonts", str(cropped_pdf)], capture_output=True, text=True, timeout=30).stdout if shutil.which("pdffonts") else ""
    return {
        "stem": stem, "pptx": str(pptx_path), "pdf": str(cropped_pdf), "png": str(final_png),
        "crop_engine": crop_engine, "png_dims": png_dims, "pdffonts": fonts_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build original airy Oral PPTX figures -> LibreOffice -> cropped PDF.")
    ap.add_argument("--ext-dir", type=Path, default=PROJECT / "results" / "ext")
    ap.add_argument("--illus-dir", type=Path, default=PROJECT / "figures" / "oral" / "illustrations_v2")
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
        cases = json.loads(args.cases_json.read_text(encoding="utf-8")) if args.cases_json.is_file() else select_showcase_instances(ctx)
        results = []
        with tempfile.TemporaryDirectory(prefix="tsg3d_oral_v2_") as td:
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
    print("ALL 4 BESPOKE ORAL V2 PPTX FIGURES BUILT & CROPPED SUCCESSFULLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
