"""Build the 16-slide 16:9 ME2503 TSG-3D Final Presentation PPTX with bilingual speaker notes.

Reads verified high-DPI figures from `figures/` and `figures/ext/` with exact
aspect-ratio preservation and writes `deliverables/ppt/ME2503_TSG3D_Final_Presentation.pptx`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Cohesive palette matching ME2503-GP figures
NAVY = RGBColor(0x20, 0x34, 0x47)
TEAL = RGBColor(0x00, 0x88, 0x75)
TEAL_DARK = RGBColor(0x00, 0x5F, 0x52)
BLUE = RGBColor(0x33, 0x65, 0x8A)
CORAL = RGBColor(0xD9, 0x6B, 0x43)
AMBER = RGBColor(0xE0, 0x9F, 0x3E)
PURPLE = RGBColor(0x6C, 0x5B, 0x7B)
SLATE = RGBColor(0x5C, 0x6B, 0x77)
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFA)
CARD_BORDER = RGBColor(0xD8, 0xE2, 0xEC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_TEXT = RGBColor(0x1B, 0x2A, 0x38)
ROW_ALT = RGBColor(0xF0, 0xF5, 0xF8)

FONT = "DejaVu Sans"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def set_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    tf = ns.notes_text_frame
    tf.text = text.strip()


def add_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill: RGBColor, line: RGBColor | None = None, line_pt: float = 0.75, rounded: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.06
    return shp


def add_textbox(slide, x, y, w, h, text: str = "", size: float = 13, bold: bool = False, color: RGBColor = DARK_TEXT,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size: float = 12.5, space_after: float = 6.0,
                bullet_color: RGBColor = TEAL):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        r_dot = p.add_run()
        r_dot.text = "▸ "
        r_dot.font.name = FONT
        r_dot.font.size = Pt(size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = bullet_color
        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT
            r_lead.font.size = Pt(size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = NAVY
        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT
        r_body.font.size = Pt(size)
        r_body.font.color.rgb = DARK_TEXT
    return tb


def add_header(slide, section_tag: str, title: str, slide_num: int, total_slides: int = 16) -> None:
    add_bg(slide, WHITE)
    # Top thin accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, TEAL)
    # Section pill
    add_textbox(slide, 0.55, 0.16, 6.0, 0.28, section_tag.upper(), size=9.5, bold=True, color=TEAL)
    # Slide title
    add_textbox(slide, 0.55, 0.40, 11.8, 0.52, title, size=22.5, bold=True, color=NAVY)
    # Subtle divider
    add_rect(slide, 0.55, 0.96, 12.23, 0.02, CARD_BORDER)
    # Footer
    add_textbox(
        slide, 0.55, 7.12, 9.5, 0.28,
        "ME2503 3D Vision · Task-Sufficient Geometry for 3D Object Recognition (TSG-3D)",
        size=8.8, color=SLATE,
    )
    add_textbox(
        slide, 11.5, 7.12, 1.28, 0.28,
        f"{slide_num} / {total_slides}",
        size=9.2, bold=True, color=NAVY, align=PP_ALIGN.RIGHT,
    )


def add_image_fit(slide, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float) -> None:
    """Insert image centered inside (box_x, box_y, box_w, box_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = box_w / box_h
    if aspect > box_aspect:
        w = box_w
        h = box_w / aspect
        x = box_x
        y = box_y + (box_h - h) / 2.0
    else:
        h = box_h
        w = box_h * aspect
        y = box_y
        x = box_x + (box_w - w) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_kpi_card(slide, x, y, w, h, kpi: str, label: str, sub: str = "", accent: RGBColor = TEAL, dark: bool = False):
    bg_col = RGBColor(0x2B, 0x42, 0x57) if dark else LIGHT_BG
    border_col = None if dark else CARD_BORDER
    add_rect(slide, x, y, w, h, bg_col, line=border_col, rounded=True)
    add_rect(slide, x, y, 0.09, h, accent)
    add_textbox(slide, x + 0.16, y + 0.08, w - 0.22, 0.45, kpi, size=22, bold=True, color=WHITE if dark else accent)
    add_textbox(slide, x + 0.16, y + 0.52, w - 0.22, 0.34, label, size=11.0, bold=True, color=WHITE if dark else NAVY)
    if sub:
        add_textbox(slide, x + 0.16, y + 0.80, w - 0.22, h - 0.86, sub, size=9.5, color=RGBColor(0xC8, 0xD6, 0xE2) if dark else SLATE)


def add_styled_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float],
                     highlight_rows: set[int] | None = None, font_size: float = 10.5):
    highlight_rows = highlight_rows or set()
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    # Header row
    for ci, hdr in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = hdr
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    # Data rows
    for ri, row in enumerate(rows):
        is_hi = ri in highlight_rows
        bg = RGBColor(0xE3, 0xF4, 0xF1) if is_hi else (WHITE if ri % 2 == 0 else ROW_ALT)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hi or (ci == 0 and is_hi)
            r.font.color.rgb = TEAL_DARK if is_hi else DARK_TEXT
    return tbl


def build_deck(repo_root: Path, out_path: Path) -> None:
    figs_ext = repo_root / "figures" / "ext"
    fig_comp = repo_root / "figures" / "comparisons.png"

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_bg(s, NAVY)
    add_rect(s, 0, 0, 0.22, 7.5, TEAL)
    add_rect(s, 0.72, 1.05, 1.8, 0.06, TEAL)
    add_textbox(s, 0.72, 1.22, 11.8, 0.40, "ME2503 3D VISION · FINAL PROJECT PRESENTATION", size=12, bold=True, color=RGBColor(0x76, 0xD7, 0xC4))
    add_textbox(
        s, 0.72, 1.72, 11.9, 1.65,
        "Task-Sufficient Geometry for 3D Object Recognition",
        size=36, bold=True, color=WHITE,
    )
    add_textbox(
        s, 0.72, 2.75, 11.6, 0.95,
        "Separating Depth, Density, Local Geometric Relations, and Geometric Disambiguation\non Real Single-View T-LESS Industrial Parts",
        size=18.5, color=RGBColor(0xD2, 0xE0, 0xEC),
    )

    add_kpi_card(s, 0.72, 4.35, 2.82, 1.48, "132 Runs", "Controlled 3-Seed Study", "69 core + 63 extension runs\n+ 2 classical SVM controls", TEAL, dark=True)
    add_kpi_card(s, 3.74, 4.35, 2.82, 1.48, "76.99%", "64-pt Compact Geometry", "+2.31 pp over 512-pt DGCNN\nwith 8× fewer pts & 247K params", AMBER, dark=True)
    add_kpi_card(s, 6.76, 4.35, 2.82, 1.48, "32×–64×", "Payload Compression", "24 KB → 768 B fp32 / 384 B fp16\n22.8× faster batched GPU", RGBColor(0x63, 0xB3, 0xED), dark=True)
    add_kpi_card(s, 9.78, 4.35, 2.82, 1.48, "30-CAD Audit", "6,398 Real Test Instances", "13.9%–35.8% paradox rate;\nCGES hits 88.7% @ k=4", CORAL, dark=True)

    add_textbox(
        s, 0.72, 6.45, 11.8, 0.45,
        "Codebase & Reproducible Artifacts: github.com/FAN040701/ME2503-GP (branch dev_lwz)   |   Interactive Demo: Geometry Detective",
        size=10.5, color=RGBColor(0x9F, 0xB3, 0xC4),
    )
    set_notes(s, """[EN] Good afternoon everyone. Today we present our ME2503 3D Vision final project: Task-Sufficient Geometry for 3D Object Recognition (TSG-3D). Rather than chasing a single benchmark number with opaque architectures, we conduct a tightly controlled 132-run empirical and geometric study on real single-view PrimeSense depth scans of 30 textureless industrial parts (T-LESS) to disentangle what geometric information truly makes sparse 3D recognition succeed—and where it breaks down.
[CN] 各位老师同学下午好！今天我们汇报 ME2503 三维视觉期末项目《面向三维物体识别的任务充分几何研究（TSG-3D）》。我们在真实单视角无纹理工业零件数据集 T-LESS 上完成了 132 组严格受控的 3-seed 实验、系统开销剖析、压力边界测试以及全量 30-CAD 几何消歧审计，系统拆解了深度、尺度、密度、局部几何与几何消歧五个核心维度。""")

    # =========================================================================
    # SLIDE 2: MOTIVATION & RESEARCH QUESTIONS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "01 · Motivation", "Beyond 'Fewer Points': Five Unresolved Questions in Sparse 3D Recognition", 2)

    add_rect(s, 0.55, 1.15, 12.23, 0.82, LIGHT_BG, line=CARD_BORDER, rounded=True)
    add_textbox(
        s, 0.72, 1.24, 11.9, 0.64,
        "Standard sparse point-cloud benchmarks report that 32–64 points suffice for high accuracy—yet silently conflate 2D silhouette cues, metric object scale, local surface orientation, outlier-resistant cleaning, and true geometric identifiability.",
        size=13.5, bold=True, color=NAVY,
    )

    rqs = [
        ("RQ1 · Information Ladder", "How much accuracy comes from 2D silhouette vs. 3D depth vs. metric scale vs. local differential geometry?", TEAL),
        ("RQ2 · True Density Sufficiency", "Does K=64 statistically match a dense P_512 reference across independent test scenes—and why does K=64→128→512 degrade?", BLUE),
        ("RQ3 · End-to-End Cost Reality", "Where does latency actually live (CPU preprocessing vs. GPU forward), and can we skip cleaning for fast Raw 3D-FPS?", AMBER),
        ("RQ4 · Failure Boundaries", "At what depth noise, dropout, or clutter occlusion does sparse 3D collapse—and when does depth-blind 2D win?", CORAL),
        ("RQ5 · Accuracy vs. Disambiguation", "When a classifier predicts the right class from 64 points, do those points geometrically exclude competing CAD shapes?", PURPLE),
    ]
    for i, (hdr, txt, col) in enumerate(rqs):
        row_y = 2.15 + i * 0.94
        add_rect(s, 0.55, row_y, 12.23, 0.80, WHITE, line=CARD_BORDER, rounded=True)
        add_rect(s, 0.55, row_y, 0.14, 0.80, col)
        add_textbox(s, 0.82, row_y + 0.08, 3.35, 0.62, hdr, size=13, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s, 4.25, row_y + 0.08, 8.35, 0.62, txt, size=12.5, color=DARK_TEXT, valign=MSO_ANCHOR.MIDDLE)

    set_notes(s, """[EN] Conventional sparse point-cloud works often treat 'fewer points' as a single axis. In reality, five distinct mechanisms are tangled together. We formulate five falsifiable research questions: separating the geometric information ladder (RQ1), testing statistical sufficiency against dense 512-point references and diagnosing non-monotonic density drops (RQ2), auditing true end-to-end latency including CPU preprocessing (RQ3), locating exact failure boundaries under noise and occlusion (RQ4), and testing whether classification accuracy actually implies geometric disambiguation against competing CAD models (RQ5).
[CN] 现有稀疏点云工作常把“少量点也能分类准”笼统归功于采样算法，却混杂了五个关键因素。我们提出五个可证伪的科学问题：拆解四级几何信息阶梯（RQ1）、相对高密 512 点参考做跨场景统计充分性检验并诊断密度上升反而掉点的机理（RQ2）、实测包含前处理的端到端真实开销（RQ3）、量化噪声与遮挡失效边界及 2D 反超交叉点（RQ4）、以及检验“分类正确是否等于几何消歧”（RQ5）。""")

    # =========================================================================
    # SLIDE 3: BENCHMARK & PROTOCOL
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "02 · Protocol", "Controlled Benchmark on Real Single-View T-LESS Industrial Parts", 3)

    # Left card: Dataset
    add_rect(s, 0.55, 1.18, 5.95, 5.72, LIGHT_BG, line=CARD_BORDER, rounded=True)
    add_textbox(s, 0.78, 1.32, 5.5, 0.36, "T-LESS PrimeSense (BOP Distribution)", size=15.5, bold=True, color=NAVY)
    add_bullets(s, 0.78, 1.78, 5.5, 4.9, [
        ("30 Textureless Industrial Parts:", "No RGB, no pose, no CAD mesh, and no ground-truth normals exposed to classifiers—pure single-view depth geometry."),
        ("Strict Capture & Scene Splits:", "9,744 train (turntable), 2,782 val (held-out capture groups), and 6,398 real test instances across 20 cluttered multi-object scenes."),
        ("Real Sensor Characteristics:", "PrimeSense structured-light depth with 1.897 mm median (5.137 mm p95) surface error and heavy real occlusion (553 instances <50% visible)."),
        ("Physical Millimeter Scale:", "1.0 coordinate unit = 100 mm; retained clouds are centered per instance while preserving exact physical scale unless explicitly ablated."),
        ("Reproducibility:", "SHA256-verified BOP archives; zero edits to core ME2503-GP baseline; modular ext/ suite with 7 unit tests."),
    ], size=12.0, space_after=8.0, bullet_color=TEAL)

    # Right card: Experimental Matrix & Bootstrap
    add_rect(s, 6.80, 1.18, 5.98, 5.72, WHITE, line=CARD_BORDER, rounded=True)
    add_textbox(s, 7.02, 1.32, 5.5, 0.36, "132-Run Controlled Matrix & Statistical Rigor", size=15.5, bold=True, color=BLUE)
    add_bullets(s, 7.02, 1.78, 5.5, 4.9, [
        ("Matched Training Schedule:", "Every neural run uses AdamW (lr 1.5e-3, cosine to 1e-5, 240 epochs), BF16 train / FP32 eval, best val-macro checkpoint, 3 fixed seeds (17, 42, 73)."),
        ("69 Core + 63 Extension Runs:", "44 complete 3-seed groups spanning PointNet, PointNet++, DGCNN, Compact XYZ, Triangle, PPF, Compact Geo, budgets K ∈ {16, 32, 64, 128, 512}, 4 input levels, and 4 selectors."),
        ("Two-Tier Paired Bootstrap (10,000 resamples):", "Class-stratified instance bootstrap (N=6,398) AND conservative 20-scene cluster bootstrap resampling independent test scenes."),
        ("Formal ε-Sufficiency Criterion:", "Strict sufficiency requires 20-scene cluster 95% CI lower bound ≥ −2.0 pp relative to the dense P_512 reference."),
        ("Dual Geometric Audit:", "Real T-LESS 30-CAD millimeter audit + zero-leakage synthetic furniture library (100 unseen test shapes)."),
    ], size=12.0, space_after=8.0, bullet_color=BLUE)

    set_notes(s, """[EN] Why T-LESS? Its 30 electrical parts are completely textureless and include closely related sister-part families, captured with a real PrimeSense depth camera in 20 cluttered scenes—giving us 6,398 real test instances with genuine sensor noise (~1.9 mm median) and heavy occlusion. Every one of our 132 neural runs shares the exact same optimizer, schedule, and 3 seeds. Crucially, because instances inside the same test scene are correlated, we evaluate every key comparison with both instance-stratified and 20-scene cluster Paired Bootstrap 95% confidence intervals over 10,000 resamples.
[CN] 选择 T-LESS 工业零件数据集的核心原因是它完全无纹理、存在大量几何高度相似的姊妹零件，且来自真实 PrimeSense 深度相机在 20 个杂乱多物体测试场景中的实拍（6,398 个测试实例，中位深度误差 1.9 mm）。全部 132 组神经网络训练严格统一优化器、240 epoch 余弦退火与 3 个固定随机种子；统计评估同时报告实例分层与 20 个独立测试场景聚类的 10,000 次 Paired Bootstrap 95% 置信区间，彻底避免同场景相关性低估方差。""")

    # =========================================================================
    # SLIDE 4: METHODOLOGY — LADDER & 9D INVARIANT GEOMETRY
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "03 · Methodology", "Four-Level Information Ladder & Compact SO(3)-Invariant Local Geometry", 4)

    # Top row: 4-level ladder boxes
    levels = [
        ("Level 0", "1D Size Only", "RMS radius r_rms\nRBF-SVM baseline", SLATE),
        ("Level 1", "Depth-Blind 2D U_K", "Camera rays (u-c)/f, z≡0\nDepth-blind 2D-FPS (zero leak)", BLUE),
        ("Level 2", "Scale-Free 3D P̂_K", "Unit-radius centered 3D\nShape only, no metric size", AMBER),
        ("Level 3", "Metric 3D + Local Geo", "100 mm units + 9D SO(3)\ninvariant edge descriptors", TEAL),
    ]
    for i, (lv, name, desc, col) in enumerate(levels):
        bx = 0.55 + i * 3.12
        add_rect(s, bx, 1.18, 2.90, 1.62, LIGHT_BG, line=col, line_pt=1.5, rounded=True)
        add_rect(s, bx, 1.18, 2.90, 0.34, col)
        add_textbox(s, bx + 0.08, 1.21, 2.74, 0.28, lv, size=10.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(s, bx + 0.10, 1.58, 2.70, 0.34, name, size=12.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        add_textbox(s, bx + 0.10, 1.94, 2.70, 0.80, desc, size=10.5, color=DARK_TEXT, align=PP_ALIGN.CENTER)
        if i < 3:
            add_textbox(s, bx + 2.90, 1.76, 0.22, 0.4, "→", size=16, bold=True, color=SLATE, align=PP_ALIGN.CENTER)

    # Bottom Left: 9D SO(3)-Invariant Edge Descriptor
    add_rect(s, 0.55, 3.04, 6.20, 3.85, WHITE, line=CARD_BORDER, rounded=True)
    add_rect(s, 0.55, 3.04, 6.20, 0.40, NAVY)
    add_textbox(s, 0.72, 3.10, 5.85, 0.30, "9D Exact SO(3)-Invariant Local Descriptor (First EdgeConv Block)", size=12.5, bold=True, color=WHITE)
    add_bullets(s, 0.72, 3.55, 5.85, 3.2, [
        ("Triangle Side Lengths (3D):", "‖p_i‖, ‖p_j‖, ‖p_j − p_i‖ — encodes exact physical scale & relative pairwise span from object centroid o = 0."),
        ("Triangle Angle Cosines (3D):", "cos α_o, cos α_i, cos α_j — encodes interior triangle proportions invariant to rigid rotation."),
        ("Unsigned PPF Normal Relations (3D):", "|n_i · n_j|, |n_i · u_ij|, |n_j · u_ij| — normals estimated via 12-NN PCA on the retained K points alone; |·| removes PCA sign ambiguity."),
        ("Compact Architecture (247,550 params):", "Static k_g=16 graph, 3 EdgeConv blocks (32→64→128), 256 fusion, max+mean pool; 100.00% SO(3) rotation agreement (transferable to DGCNN with +192 params)."),
    ], size=11.5, space_after=7.0, bullet_color=TEAL)

    # Bottom Right: Coverage-Cell Voronoi Augmentation
    add_rect(s, 6.98, 3.04, 5.80, 3.85, LIGHT_BG, line=CARD_BORDER, rounded=True)
    add_rect(s, 6.98, 3.04, 5.80, 0.40, BLUE)
    add_textbox(s, 7.15, 3.10, 5.45, 0.30, "Coverage-Cell Voronoi Training (cell_noise)", size=12.5, bold=True, color=WHITE)
    add_bullets(s, 7.15, 3.55, 5.45, 3.2, [
        ("Problem with Fixed FPS Training:", "Training only on deterministic FPS representatives overfits to fixed discrete edge spacing and anchor geometry."),
        ("Voronoi Cell Partition:", "Partition the 512-point cleaned CC-FPS pool into K Voronoi cells anchored at the first K FPS points."),
        ("Representative Jittering:", "During training, sample 1 real observed surface point uniformly from each cell every epoch + SO(3) rotation + U(0, 1 mm) jitter."),
        ("Measured Impact (+2.36 pp):", "Lifts K=64 Compact Geo from 74.63% (noise) to 76.99% (cell_noise), Scene 95% CI [+1.18, +3.47] pp, with zero test-time cost."),
    ], size=11.5, space_after=7.0, bullet_color=BLUE)

    set_notes(s, """[EN] Our methodology cleanly decouples geometric inputs into four nested levels with zero depth leakage: Level 1 uses strictly depth-blind 2D-FPS on normalized camera rays with z=0; Level 2 normalizes 3D clouds to unit radius to remove metric size; Level 3 restores millimeter scale and introduces a 9D exact SO(3)-invariant local edge descriptor combining triangle geometry and unsigned 12-NN PCA normal relations. Pairing this with Coverage-Cell Voronoi sampling during training yields +2.36 pp over fixed-FPS training at zero inference overhead.
[CN] 方法设计由两条主线构成：一是零深度泄漏的四级几何信息阶梯——Level 1 严格在相机归一化射线平面做 2D-FPS 且令 z≡0，Level 2 做单位球去尺度仅保留纯 3D 形状，Level 3 恢复物理毫米尺度并注入 9 维严格 SO(3) 旋转不变的局部三角与无符号法向（PPF）特征（仅 24.7 万参数，旋转一致率 100.00%）；二是训练期 Voronoi 覆盖胞元采样（cell_noise），不增加任何推理开销即可净增 +2.36 pp。""")

    # =========================================================================
    # SLIDE 5: FINDING 1 — INFORMATION LADDER & DENSITY CURVE (FIG 1)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "04 · Finding 1 — Information Ladder", "Every Geometric Modality Separates Cleanly at K = 64 (Scene-Significant)", 5)

    add_image_fit(s, figs_ext / "fig1_info_ladder_and_density.png", 0.45, 1.08, 12.43, 4.45)

    # Bottom 4 callout strips
    strips = [
        ("+19.22 pp", "2D Normalization", "U_ang 23.9% → U_norm 43.1%\nRemoves camera distance scale shift", BLUE),
        ("+9.49 / +18.56 pp", "Depth + 3D Cleaning", "Same 2D pts + depth: 52.6%\n+ 3D CC-FPS cleaning: 71.2%", AMBER),
        ("+11.35 / +5.94 pp", "Local Diff. Geometry", "Scale-free: 59.2% → 70.5%\nMetric 3D: 71.1% → 77.0%", TEAL),
        ("+6.45 / +11.86 pp", "Physical Metric Scale", "Geo: 70.5% → 77.0% (+6.45)\nXYZ: 59.2% → 71.1% (+11.86)", CORAL),
    ]
    for i, (val, title, desc, col) in enumerate(strips):
        bx = 0.55 + i * 3.12
        add_rect(s, bx, 5.64, 2.96, 1.32, LIGHT_BG, line=CARD_BORDER, rounded=True)
        add_rect(s, bx, 5.64, 2.96, 0.08, col)
        add_textbox(s, bx + 0.10, 5.76, 2.76, 0.34, val, size=16.5, bold=True, color=col)
        add_textbox(s, bx + 0.10, 6.10, 2.76, 0.24, title, size=10.5, bold=True, color=NAVY)
        add_textbox(s, bx + 0.10, 6.34, 2.76, 0.56, desc, size=9.2, color=SLATE)

    set_notes(s, """[EN] Figure 1 presents our first two headline discoveries. In Panel A, every rung of the 64-point information ladder produces a large, 20-scene statistically significant jump: normalizing 2D rays eliminates projective distance shift (+19.22 pp); adding metric depth to the exact same 2D-FPS pixels adds +9.49 pp, while depth-enabled 3D outlier cleaning adds another +18.56 pp; scale-free 3D shape jumps +16.04 pp over 2D silhouettes, and local differential geometry lifts scale-free 3D by another +11.35 pp to 70.54%—nearly matching metric XYZ without knowing object size! Restoring metric scale adds the final +6.45 pp to 76.99%. In Panel B, even 512-point 2D silhouettes (49.32%) trail 16-point 3D geometry (63.98%) by 14.66 pp: dense 2D cannot substitute for sparse 3D.
[CN] 图 1 展示了信息阶梯与密度充分性曲线。左图在 K=64 下把每一级信息贡献彻底量化：2D 射线归一化消除视距缩放漂移（+19.22 pp）；同像素点注入深度先增 +9.49 pp，利用深度做 3D 连通域去噪再增 +18.56 pp；去尺度纯 3D 形状叠加局部几何可达 70.54%，几乎追平有尺度的 XYZ 模型；恢复物理毫米尺度再增 +6.45 pp 至 76.99%。右图表明即便把 2D 轮廓加密 8 倍到 512 点（49.32%），仍比仅 16 个点的 3D 局部几何（63.98%）低 14.66 pp。""")

    # =========================================================================
    # SLIDE 6: FINDING 2 — DENSITY SUFFICIENCY VS P_512 (COMPARISONS + TABLE)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "05 · Finding 2 — Density Sufficiency", "64-Point Compact Geometry Strictly Outperforms Dense 512-Point References", 6)

    add_image_fit(s, fig_comp, 0.45, 1.08, 7.15, 5.85)

    # Right summary table + highlights
    add_textbox(s, 7.75, 1.12, 5.0, 0.34, "Sufficiency vs. Strongest Dense Ref (DGCNN P_512)", size=13, bold=True, color=NAVY)
    add_styled_table(
        s, 7.75, 1.50, 5.05, 3.55,
        ["Model (Budget)", "Params", "Macro %", "Δ vs P_512 [Scene CI]"],
        [
            ["DGCNN XYZ (512)", "1.81M", "74.68", "Reference (0.00)"],
            ["DGCNN XYZ (128)", "1.81M", "74.68", "-0.01 [-0.95, +1.08]"],
            ["Compact Geo (512)", "248K", "72.71", "-1.97 [-3.02, -0.87]"],
            ["Compact Geo (64, noise)", "248K", "74.63", "-0.05 [-1.01, +0.79]"],
            ["Compact Geo (64, cell)", "248K", "76.99", "+2.31 [+0.81, +3.71]"],
            ["DGCNN + Geo (64, cell)", "1.81M", "77.29", "+2.61 [+1.24, +3.89]"],
            ["Compact Geo (32, cell)", "248K", "73.64", "-1.04 [-2.24, +0.11]"],
            ["Compact Geo (16, cell)", "248K", "63.98", "-10.71 [-13.15, -8.87]"],
        ],
        [1.92, 0.72, 0.78, 1.63],
        highlight_rows={4, 5},
        font_size=9.2,
    )

    add_rect(s, 7.75, 5.20, 5.05, 1.72, LIGHT_BG, line=TEAL, line_pt=1.2, rounded=True)
    add_bullets(s, 7.88, 5.28, 4.82, 1.58, [
        ("Dense Plateau:", "DGCNN XYZ saturates completely from K=128 (74.68%) to K=512 (74.68%, Δ = −0.01 pp)."),
        ("Strict K* = 64:", "247K Compact Geo beats 512-pt DGCNN by +2.31 pp (8× fewer pts, 86.3% fewer params) and matches it even without cell_noise (−0.05 pp)."),
        ("Ultra-Sparse K=16:", "Local geometry jumps +16.35 pp over XYZ (47.6%→64.0%), beating 64-pt PointNet (62.96%)."),
    ], size=10.3, space_after=4.5, bullet_color=TEAL)

    set_notes(s, """[EN] Comparing directly against our dense P_512 references settles density sufficiency decisively. Full-width DGCNN XYZ hits a completely flat plateau between 128 and 512 points (74.68% vs. 74.68%, delta -0.01 pp). Our 64-point Compact Geometry model (247K parameters) beats 512-point DGCNN (1.81M parameters) by +2.31 pp with a 20-scene 95% CI of [+0.81, +3.71] pp, and even under the identical fixed-FPS noise recipe matches it within 0.05 pp! Adding the exact same 9D descriptor to full-width DGCNN (+192 params) reaches 77.29%, statistically indistinguishable from our compact 247K backbone (+0.30 pp, Scene CI [-0.28, +0.86]).
[CN] 相对 512 点高密参考的统计检验彻底坐实了稀疏充分性：181 万参数的 DGCNN XYZ 从 128 点到 512 点完全停滞（74.68% vs 74.68%，差值 -0.01 pp），而仅 24.7 万参数的 64 点 Compact Geometry（76.99%）在 20 场景聚类检验下严格反超 +2.31 pp（置信区间 [+0.81, +3.71] pp），即便去掉胞元增广在相同 noise 配方下也以 1/8 点数完全追平（-0.05 pp）。同时，仅 16 点的局部几何（63.98%）就以 1/4 点数反超 64 点 PointNet（62.96%）。""")

    # =========================================================================
    # SLIDE 7: MECHANISTIC DIAGNOSIS OF K=64 -> 128 -> 512 DIP (FIG 6B)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "06 · Mechanistic Diagnosis", "Why Does Denser Sampling (K = 64 → 128 → 512) Hurt Local Geometry?", 7)

    add_image_fit(s, figs_ext / "fig6_selector_and_k128_diagnosis.png", 0.45, 1.08, 12.43, 4.18)

    # Bottom two diagnostic cards
    add_rect(s, 0.55, 5.38, 5.95, 1.56, WHITE, line=CORAL, line_pt=1.3, rounded=True)
    add_textbox(s, 0.72, 5.46, 5.6, 0.30, "Hypothesis 1 (Falsified): Voronoi Pool Starvation", size=12.5, bold=True, color=CORAL)
    add_textbox(
        s, 0.72, 5.80, 5.6, 1.05,
        "At K=128, a 512-pt pool leaves only 4 pts/cell vs. 8 at K=64. Expanding to all valid points (up to 2,048, cell_noise_full) gives 76.25% ± 0.49% vs. baseline 76.26% ± 0.25% (Δ = −0.01 pp, Scene CI [−0.49, +0.61]) — zero recovery.",
        size=11.0, color=DARK_TEXT,
    )

    add_rect(s, 6.75, 5.38, 6.03, 1.56, LIGHT_BG, line=TEAL, line_pt=1.3, rounded=True)
    add_textbox(s, 6.92, 5.46, 5.7, 0.30, "Hypothesis 2 (Confirmed): Normal-SNR Scaling Law  δθ ∝ σ√(K/k_n)", size=12.5, bold=True, color=TEAL)
    add_textbox(
        s, 6.92, 5.80, 5.7, 1.05,
        "With fixed k_n=12, raising K contracts patch chord r_k ∝ √(k_n/K), amplifying PrimeSense depth noise (~1.9 mm) into PCA normal jitter! Matching radius (k_n=24 at K=128) recovers 41% of the dip (76.56%); at K=512 (2.83× tighter chord), train hits 98.8% while real test drops to 72.71%!",
        size=11.0, color=DARK_TEXT,
    )

    set_notes(s, """[EN] A fascinating anomaly appeared in our scaling curves: Compact Geometry peaks at K=64 (76.99%), dips significantly at K=128 (76.26%, Scene CI [-1.32, -0.14]), and drops sharply to 72.71% at K=512 despite 98.84% training accuracy! We directly tested two competing hypotheses. First, expanding the Voronoi sampling pool to 2,048 points (cell_noise_full) produces 76.25% vs. 76.26%—falsifying pool starvation with zero recovery. Second, first-principles differential geometry tells us that for fixed k_n=12 neighbors, patch radius shrinks as r_k ~ sqrt(k_n/K), so sensor noise sigma amplifies PCA normal tilt error by delta_theta ~ sigma * sqrt(K/k_n). Doubling k_n to 24 at K=128 recovers 41% of the dip (76.56%), while K=512 suffers 2.83x worse normal SNR—explaining why sparse K=64 acts as an optimal physical low-pass filter!
[CN] 一个极具启发性的现象是：局部几何模型在 K=64 达到峰值（76.99%），K=128 显著下跌（76.26%），K=512 虽训练达 98.84%、验证 87.64%，真实测试却跌至 72.71%。我们做了双假说受控诊断：扩大 Voronoi 采样池至全量 2048 点（cell_noise_full）仅得 76.25%，彻底证伪采样池枯竭；而从微分几何信噪比出发，固定 k_n=12 时局部弦长 r_k ∝ √(k_n/K)，法向倾角误差 δθ ∝ σ√(K/k_n)——把 k_n 翻倍到 24（半径匹配）可回收 41% 跌幅（76.56%），而 512 点下弦长缩短 2.83 倍导致法向噪声放大与转台域过拟合！""")

    # =========================================================================
    # SLIDE 8: FINDING 3 — END-TO-END COST & RAW 3D-FPS OUTLIER TRAP (FIG 2)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "07 · Finding 3 — System Cost & Selection Trap", "CPU Cleaning Dominates Single-Frame Cost—Yet Skipping It Is Catastrophic", 8)

    add_image_fit(s, figs_ext / "fig2_system_cost.png", 0.45, 1.08, 12.43, 4.10)

    # Bottom trap callout + table
    add_rect(s, 0.55, 5.30, 5.85, 1.65, RGBColor(0xFD, 0xF2, 0xEE), line=CORAL, line_pt=1.3, rounded=True)
    add_textbox(s, 0.72, 5.38, 5.5, 0.30, "⚠  The Raw 3D-FPS Outlier Trap (Matched noise, K=64)", size=12.5, bold=True, color=CORAL)
    add_textbox(
        s, 0.72, 5.72, 5.5, 1.15,
        "Because FPS greedily maximizes Euclidean span, running Raw 3D-FPS (0.34 ms) without cleaning systematically harvests boundary flying-pixels—dropping −2.58 pp (XYZ) and −3.88 pp (Geo, Scene CI [−6.30, −1.54]) BELOW uniform random sampling! Adding SOR (+9.99 pp) and CC (+8.23 pp) yields +18.21 pp total recovery.",
        size=10.8, color=DARK_TEXT,
    )

    add_styled_table(
        s, 6.60, 5.30, 6.18, 1.65,
        ["Selector (K=64)", "CPU L_repr", "XYZ %", "Geo %", "Geo Step Δ"],
        [
            ["Random", "0.06 ms", "53.22", "60.29", "baseline"],
            ["Raw 3D-FPS", "0.34 ms", "50.64", "56.42", "−3.88 pp*"],
            ["SOR + FPS", "5.70 ms", "60.82", "66.40", "+9.99 pp*"],
            ["SOR + CC + FPS", "13.24 ms", "71.19", "74.63", "+8.23 pp*"],
        ],
        [1.52, 1.05, 0.90, 0.90, 1.81],
        highlight_rows={3},
        font_size=10.0,
    )

    set_notes(s, """[EN] Honest systems analysis requires measuring both preprocessing L_repr and GPU classification L_cls. On an H100 GPU, single-instance neural inference takes only 1.72 ms for 64-point Compact Geometry—but CPU SOR+CC+FPS preprocessing takes 13.24 ms (7.7x slower, 88.5% of total single-frame latency). Can we just drop cleaning and use fast Raw 3D-FPS (0.34 ms)? No! Our selector ablation exposes the Raw 3D-FPS Outlier Trap: Raw 3D-FPS actually drops -3.88 pp BELOW random sampling on local geometry (56.42% vs. 60.29%) because farthest-point sampling actively hunts depth flying-pixels on imperfect mask borders, poisoning PCA normals. SOR recovers +9.99 pp and CC adds +8.23 pp. Thus, cleaning is indispensable—and porting SOR+CC to GPU is the real latency lever.
[CN] 系统的端到端延迟测试揭示了关键工程真相：H100 上 64 点神经网络单帧前向仅需 1.72 ms，但 CPU 侧 SOR+CC+FPS 前处理耗时 13.24 ms（占总延迟 88.5%）。能否跳过清洗直接用 0.34 ms 的 Raw 3D-FPS？选择器消融给出了明确否定：未清洗的 Raw 3D-FPS 会主动搜集掩码边缘的深度飞点，在局部几何模型上反比随机采样低 -3.88 pp（56.42% vs 60.29%）；加上 SOR 与连通域过滤后合计挽回 +18.21 pp。因此实时部署绝不能删去噪，而应将 SOR+CC 迁移至 GPU 融合算子。""")

    # =========================================================================
    # SLIDE 9: SYSTEM EFFICIENCY — STORAGE, THROUGHPUT & INTERNAL BREAKDOWN
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "08 · System Efficiency", "Where Compact Geometry Wins: Bandwidth, Batch Throughput & PCA Scaling", 9)

    add_styled_table(
        s, 0.55, 1.22, 12.23, 3.30,
        ["Representation / Model", "K", "Params", "Payload (fp32 / fp16)", "b1 GPU (ms)", "b64 / inst (ms)", "Speedup vs 512 Geo"],
        [
            ["Dense XYZ + tri_ppf_local", "512", "248K", "6,144 B / 3,072 B", "2.05", "0.746", "1.0×"],
            ["Dense XYZ + DGCNN", "512", "1.81M", "6,144 B / 3,072 B", "1.68", "0.261", "2.9×"],
            ["DGCNN XYZ (Core Baseline)", "128", "1.81M", "1,536 B / 768 B", "1.63", "0.064", "11.7×"],
            ["DGCNN + Geometry", "64", "1.81M", "768 B / 384 B", "2.57", "0.053", "14.0×"],
            ["Compact Geo (Flagship)", "64", "248K", "768 B / 384 B (32–64×)", "1.72", "0.033", "22.8×"],
            ["Compact Geo (Ultra-Sparse)", "32", "248K", "384 B / 192 B (64–128×)", "1.74", "0.028", "26.4×"],
            ["Compact XYZ", "64", "247K", "768 B / 384 B", "0.84", "0.017", "44.4×"],
        ],
        [3.15, 0.65, 0.90, 2.58, 1.35, 1.55, 2.05],
        highlight_rows={4},
        font_size=10.5,
    )

    add_kpi_card(s, 0.55, 4.82, 3.88, 2.05, "91.2%", "kNN + PCA eigh at K=512 (b64)", "At K=512 (b64): kNN takes 21.34 ms (44.7%) + PCA eigh takes 22.17 ms (46.5%) out of 47.73 ms total!", CORAL)
    add_kpi_card(s, 4.72, 4.82, 3.88, 2.05, "22.8× / 8.0×", "Batched GPU Throughput Gain", "64-pt Compact Geo (0.033 ms/inst) is 22.8× faster than 512-pt Geo and 8.0× faster than 512-pt DGCNN!", TEAL)
    add_kpi_card(s, 8.90, 4.82, 3.88, 2.05, "384 Bytes", "64-pt fp16 Payload Size", "32×–64× smaller than 2,048-pt XYZ (24 KB) and 22.7× smaller than a 64×64 uint16 depth crop (8.5 KB).", BLUE)

    set_notes(s, """[EN] So where do the real computational wins of 64-point compact geometry come from? Three concrete places: first, transmission and storage shrink 32x to 64x (down to just 384 bytes in fp16, 22.7x smaller than even a tiny 64x64 depth crop); second, parameter count drops 86.3% versus DGCNN (0.94 MB vs. 6.89 MB); third, in batched multi-object scenes (batch=64), 64-point Compact Geometry runs in 0.033 ms per instance—22.8x faster than 512-point Compact Geometry and 8.0x faster than 512-point DGCNN. Internal GPU profiling pinpoints why: at K=512, O(K^2) kNN (21.3 ms) and batched 3x3 PCA eigendecomposition (22.2 ms) consume 91.2% of runtime.
[CN] 明确了前处理瓶颈后，64 点紧凑几何的真实系统优势体现在三个方面：传输/存储压缩 32–64 倍（fp16 仅 384 字节，比 64×64 原始深度图块还小 22.7 倍）；模型参数减少 86.3%（仅 0.94 MB）；多物体批量推理（batch=64）单实例仅 0.033 ms，比 512 点局部几何快 22.8 倍、比 512 点 DGCNN 快 8.0 倍——内部算子剖析表明，512 点下 kNN 与 3×3 PCA 特征值分解吃掉了 91.2% 的 GPU 算力。""")

    # =========================================================================
    # SLIDE 10: FINDING 4 — FAILURE BOUNDARIES & DEPTH CROSSOVER (FIG 3)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "09 · Finding 4 — Failure Boundaries", "Sparse K=64 Beats Dense K=512 Under Noise; 2D Overtakes 3D Above 3.7 mm", 10)

    add_image_fit(s, figs_ext / "fig3_failure_boundaries.png", 0.45, 1.08, 12.43, 4.35)

    add_kpi_card(s, 0.55, 5.54, 3.90, 1.42, "+18.12 pp", "Sparse vs Dense @ σ = 2 mm", "K=64 Geo (65.4%) beats K=512 Geo (47.3%) & K=512 DGCNN (64.5%) — proving δθ ∝ √K!", TEAL)
    add_kpi_card(s, 4.71, 5.54, 3.90, 1.42, "σ ≈ 3.7 mm", "Depth-Blind 2D Crossover", "Above ~3.7 mm iso noise, depth-blind 2D U_64 (43.2% flat) beats ALL 3D models by +16.5–31.4 pp.", CORAL)
    add_kpi_card(s, 8.87, 5.54, 3.90, 1.42, "52.2% / 46.0%", "50% Dropout Resilience", "k_n=24 (52.2%) & K=64 Geo (46.0%) outlast 512-pt DGCNN (36.5%); 2D collapses to 5.9%.", BLUE)

    set_notes(s, """[EN] Figure 3 reveals one of the sharpest discoveries of our entire study. Under 2 mm isotropic sensor noise (Panel A), sparse 64-point Compact Geometry maintains 65.44%—beating 512-point DGCNN (64.53%) and beating 512-point Compact Geometry (47.32%) by an astonishing +18.12 percentage points! This independently validates our normal-SNR law: sparser points maintain a wider physical chord for PCA normals. Equally important, around 3.7 mm isotropic noise, every single 3D model drops below our depth-blind 2D silhouette baseline (43.15% black dashed line), giving a clean quantitative crossover for sensor-adaptive fallback. In Panel B, under 50% point dropout, wide-neighborhood local geometry (k_n=24 at 52.2%, K=64 at 46.0%) strongly outperforms 512-point DGCNN (36.5%).
[CN] 图 3 零重训压力测试给出了极其震撼的物理验证：在 2 mm 各向同性深度噪声下，64 点紧凑几何保持 65.44%，反超 512 点 DGCNN（64.53%），更比 512 点紧凑几何（47.32%）高出整整 +18.12 pp，从噪声响应侧面独立证实了法向信噪比缩放定律 δθ ∝ σ√(K/k_n)！当噪声超过约 3.7 mm 时，全部 3D 模型跌穿恒定 43.15% 的无深度 2D 轮廓基线（黑色虚线），标定了 3D 识别的精确失效交叉点。""")

    # =========================================================================
    # SLIDE 11: REAL CLUTTER VISIBILITY & PER-CLASS DIAGNOSIS (FIG 4)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "10 · Clutter & Per-Class Diagnosis", "Local Geometry Improves 27/30 Parts; Metric Scale Resists Partial Occlusion", 11)

    add_image_fit(s, figs_ext / "fig4_per_class_diagnosis.png", 0.45, 1.08, 8.35, 5.82)

    # Right column: Real BOP visibility table + insights
    add_textbox(s, 8.95, 1.15, 3.85, 0.34, "Real BOP Clutter Visibility (OA %)", size=13, bold=True, color=NAVY)
    add_styled_table(
        s, 8.95, 1.54, 3.85, 2.38,
        ["Model (K)", "≥0.90", "0.50–.75", "<0.50"],
        [
            ["Geo (64)", "90.37", "47.47", "15.97"],
            ["Geo (16)", "72.29", "44.48", "19.89"],
            ["Geo (512)", "87.48", "38.70", "9.70"],
            ["DGCNN (512)", "89.85", "42.55", "15.67"],
            ["Scale-Free (64)", "84.00", "34.32", "6.75"],
            ["2D U_64", "61.19", "8.81", "4.10"],
        ],
        [1.36, 0.83, 0.86, 0.80],
        highlight_rows={0},
        font_size=9.5,
    )

    add_rect(s, 8.95, 4.10, 3.85, 2.78, LIGHT_BG, line=CARD_BORDER, rounded=True)
    add_bullets(s, 9.06, 4.20, 3.65, 2.60, [
        ("Broad Gains (27/30 Parts):", "Top lifts on fine-featured housings: Obj 25 (+21.1 pp), Obj 22 (+17.3 pp), Obj 27 (+16.8 pp), Obj 19 (+14.7 pp)."),
        ("Why Metric Beats Scale-Free Under Occlusion:", "Occlusion shrinks visible r_max, distorting unit-sphere normalized patches (84.0%→6.8%), while metric mm lengths stay exact (90.4%→16.0%)."),
        ("Single-View Occlusion Floor:", "At <50% visibility (n=553), even 512-pt models drop below 16% — demanding multi-view active sensing."),
    ], size=10.2, space_after=5.5, bullet_color=TEAL)

    set_notes(s, """[EN] Looking at individual T-LESS parts in Figure 4, local geometry improves 27 out of 30 industrial parts—with massive gains of +14.7 to +21.1 pp on intricate housings and brackets like Objects 25, 22, 27, and 19. Stratifying by real BOP scene visibility on the right reveals two key insights: first, on clean unoccluded parts (visibility >= 0.90, nearly 4,000 instances), 64-point Compact Geometry already achieves 90.37% overall accuracy! Second, under partial occlusion, metric 3D dramatically outperforms scale-free normalization (47.5% vs. 34.3% at 0.50–0.75 visibility; 16.0% vs. 6.8% below 0.50), because cutting off part of an object shrinks its bounding radius and distorts all scale-normalized distances, whereas metric millimeter distances remain uncorrupted on the surviving visible surface.
[CN] 图 4 展示了全部 30 个工业零件的逐类诊断：局部几何在 27/30 个零件上带来正向增益，在 Obj 25（+21.1 pp）、Obj 22（+17.3 pp）、Obj 27（+16.8 pp）等精细结构件上提升尤为显著。右侧按 BOP 真实可见度分层显示：无遮挡（≥90%）时 64 点紧凑几何准确率高达 90.37%；遮挡加重时，保留物理尺度的模型显著强于单位球归一化（47.5% vs 34.3%），因为遮挡会压缩可见外接球半径并扭曲归一化特征，而物理毫米距离在未遮挡区域保持精确不变。""")

    # =========================================================================
    # SLIDE 12: FINDING 5 — 30-CAD GEOMETRIC AUDIT & CGES (FIG 5)
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "11 · Finding 5 — Accuracy vs. Disambiguation", "Classifier Correctness ≠ Geometric Disambiguation (Real 30-CAD Audit)", 12)

    add_image_fit(s, figs_ext / "fig5_geometric_disambiguation.png", 0.45, 1.08, 12.43, 4.25)

    add_kpi_card(s, 0.55, 5.46, 3.90, 1.48, "13.9% / 35.8%", "Paradox Rate (τ = 5 mm, K=64)", "Correctly classified 64-pt clouds still geometrically compatible with ≥1 competing CAD (strict / q95)!", CORAL)
    add_kpi_card(s, 4.71, 5.46, 3.90, 1.48, "p = 1.6×10⁻⁵", "Confusion ↔ CAD Ambiguity", "30×30 neural confusion correlates significantly with CAD geometric compatibility (sister parts 25↔26, 21↔22).", BLUE)
    add_kpi_card(s, 8.87, 5.46, 3.90, 1.48, "88.7% @ k=4", "Label-Free CGES Disambiguation", "Matches 91.9% ceiling by k=8 (0.076 ms GPU); Grad Saliency gets only 10.9% (WORSE than random 15.7%!).", TEAL)

    set_notes(s, """[EN] Finally, we test our central conceptual question from the proposal: when our 64-point model classifies an industrial part correctly, do those 64 points actually rule out all 29 competing T-LESS CAD models? Calibrating tolerance tau = 5 mm directly to real PrimeSense p95 surface error (5.14 mm), we find that 13.89% (strict max) to 35.83% (outlier-robust q95) of correctly classified instances remain geometrically compatible with at least one wrong CAD model—confirming the Classification-Disambiguation Paradox on real industrial parts! Furthermore, classifier gradient saliency selects points with higher ambiguity (10.91% zero-ambiguity at k=4) than uniform random sampling (15.68%). In contrast, our monotone submodular Label-Free CGES reaches 88.65% disambiguation with just 4 points and hits the 91.86% single-view ceiling by k=8—and matches the exact k*=2 optimum on unseen synthetic furniture (Panel C).
[CN] 最后我们验证开题报告的核心命题：分类正确是否等于几何消歧？将容忍度标定至真实传感器 95 分位误差 τ = 5 mm 后，全量 6,398 实例的 30-CAD 审计表明：在被 64 点模型正确分类的样本中，仍有 13.89%（严格最大距离）至 35.83%（q95）在几何上兼容至少一个错误 CAD 零件，且神经网络 30×30 混淆矩阵与 CAD 几何歧义显著正相关（p = 1.6×10^-5）。更惊人的是，分类器梯度显著性选点在 k=4 仅达 10.91% 零歧义（低于随机采样 15.68%），而无标签次模贪心 CGES 仅用 4 点即达 88.65%、8 点触顶 91.86% 单视角可辨识上限。""")

    # =========================================================================
    # SLIDE 13: FUNDAMENTAL TENSION — COVERAGE VS CONTRASTIVE DISAMBIGUATION
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "12 · Core Structural Insight", "Fundamental Tension: Spatial Coverage vs. Contrastive Disambiguation", 13)

    # Two contrasting cards
    add_rect(s, 0.55, 1.18, 5.95, 4.15, LIGHT_BG, line=TEAL, line_pt=1.5, rounded=True)
    add_rect(s, 0.55, 1.18, 5.95, 0.44, TEAL)
    add_textbox(s, 0.72, 1.24, 5.6, 0.32, "Objective A: Uniform Spatial Coverage (CC-FPS)", size=13.5, bold=True, color=WHITE)
    add_bullets(s, 0.72, 1.76, 5.6, 3.45, [
        ("What It Optimizes:", "Maximizes minimum pairwise spacing across the entire visible object surface."),
        ("Why Neural Classifiers Need It:", "Provides well-conditioned chord baselines r_k for 12-NN PCA surface normals and isotropic EdgeConv receptive fields."),
        ("Measured Neural Accuracy (K=64):", "77.00% macro (zero-shot) vs. 62.00% Random."),
        ("Geometric Limitation:", "Spends most points on shared body regions; needs k=64 to reach 85.9% zero-ambiguity vs. CGES 88.7% at k=4."),
    ], size=12.0, space_after=8.0, bullet_color=TEAL)

    add_rect(s, 6.80, 1.18, 5.98, 4.15, WHITE, line=CORAL, line_pt=1.5, rounded=True)
    add_rect(s, 6.80, 1.18, 5.98, 0.44, CORAL)
    add_textbox(s, 6.98, 1.24, 5.6, 0.32, "Objective B: Contrastive Disambiguation (CGES)", size=13.5, bold=True, color=WHITE)
    add_bullets(s, 6.98, 1.76, 5.6, 3.45, [
        ("What It Optimizes:", "Greedily picks isolated discriminative landmarks that maximize exclusions d(p, S_m) > τ against competing CADs."),
        ("Zero-Shot Neural Collapse:", "Feeding 64 CGES points into coverage-trained tri_ppf_local crashes macro accuracy from 77.00% → 8.08% (Saliency: 12.53%)!"),
        ("Outlier-Trimming Fragility (q95):", "Single-point CGES drops under q95 from k=4 (62.1%) to k=32 (41.2%) because 5% trimming discards lone rejecting points."),
        ("Design Implication:", "Noise-robust verification requires redundant m-coverage; neural backbones require spatial coverage—do not conflate them!"),
    ], size=12.0, space_after=8.0, bullet_color=CORAL)

    # Bottom Geometry Detective Interactive Demo Banner
    add_rect(s, 0.55, 5.52, 12.23, 1.42, NAVY, rounded=True)
    add_rect(s, 0.55, 5.52, 0.16, 1.42, AMBER)
    add_textbox(s, 0.88, 5.62, 11.7, 0.34, "Interactive Intuition Check · Geometry Detective (Exact k* = 2 Verification)", size=13.5, bold=True, color=AMBER)
    add_textbox(
        s, 0.88, 6.00, 11.7, 0.82,
        "Synthetic library: Chair = Stool ∪ Wall Shelf  →  8 points on the shared seat leave 2 competitors; zero singletons exist; CGES finds exact k*=2 (1 leg + 1 backrest).   Live Interactive Web Demo:  https://li-wenzhan.github.io/geometry-detective-3dv/?stage=1",
        size=11.5, color=WHITE,
    )

    set_notes(s, """[EN] Putting the neural classification and CAD disambiguation results side by side exposes a fundamental structural tension rarely discussed in point-cloud literature. When we feed the 64 maximally disambiguating CGES points zero-shot into our flagship coverage-trained tri_ppf_local classifier, accuracy collapses from 77.00% to 8.08%! Why? Because CGES clusters points on isolated extreme exclusion landmarks, destroying the uniform spatial coverage required to compute stable local PCA normals. Conversely, under outlier-robust q95 compatibility, single-point strict CGES loses robustness once k >= 20 because 5% trimming discards lone rejecting points. This proves recognition backbones and geometric verification have fundamentally distinct sampling objectives. Our interactive Geometry Detective web demo makes this exact k*=2 intuition tangible.
[CN] 将神经分类与 CAD 消歧并置，揭示了点云领域长期被忽视的深层结构张力：把消歧能力最强的 64 个 CGES 点直接送入覆盖训练的 tri_ppf_local，分类精度会从 77.00% 断崖暴跌至 8.08%！因为 CGES 把点聚集在少数极端排他地标上，破坏了局部 PCA 法向估算所需的均匀空间覆盖；反之，在抗噪 q95 准则下，单点严格 CGES 在 k≥20 时也会因 5% 裁剪而丢失孤立排他点。因此“均匀覆盖服务于神经表征、冗余对比证据服务于几何核验”，两者不可混为一谈。下方可结合我们的交互式 Geometry Detective 网页直观演示 k*=2 的精确消歧机制。""")

    # =========================================================================
    # SLIDE 14: DEPLOYMENT PLAYBOOK & LIMITATIONS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "13 · Engineering Guide & Scope", "Actionable Deployment Playbook & Explicit Study Boundaries", 14)

    add_rect(s, 0.55, 1.18, 6.55, 5.72, LIGHT_BG, line=TEAL, line_pt=1.3, rounded=True)
    add_textbox(s, 0.78, 1.32, 6.1, 0.36, "Actionable 3D Perception Playbook", size=15.5, bold=True, color=TEAL_DARK)
    add_bullets(s, 0.78, 1.78, 6.1, 4.95, [
        ("1. Default Operating Point (K=64 Metric Geo + cell_noise):", "Peak accuracy (76.99%), 100% SO(3) invariance, 384 B fp16 payload, 0.033 ms/inst batched GPU, and highest noise stability."),
        ("2. Never Run Uncleaned 3D-FPS on Real Depth:", "Always run SOR+CC before FPS (or fall back to uniform random if compute-starved); raw FPS loses −3.88 pp vs. random."),
        ("3. Scale k_n Proportionally with Density K:", "If increasing K beyond 64, scale k_n ∝ K to hold patch radius r_k constant and avoid normal-SNR collapse."),
        ("4. Sensor-Adaptive 2D Fallback (σ > 3.7 mm):", "Under heavy depth corruption or reflective ToF failure, switch to depth-blind normalized 2D silhouettes U_64 (43.15% invariant)."),
        ("5. Decouple Recognition from CAD Verification:", "Feed uniform CC-FPS points to the neural classifier, then run redundant contrastive verification or next-best-view sensing on sister-part ambiguities."),
    ], size=11.8, space_after=8.0, bullet_color=TEAL)

    add_rect(s, 7.35, 1.18, 5.43, 5.72, WHITE, line=CARD_BORDER, rounded=True)
    add_textbox(s, 7.58, 1.32, 5.0, 0.36, "Honest Limitations & Future Work", size=15.5, bold=True, color=NAVY)
    add_bullets(s, 7.58, 1.78, 5.0, 4.95, [
        ("Ground-Truth Visible Masks:", "Inputs crop depth via BOP visible masks; noisy real-time instance segmentation will amplify boundary bleed, making GPU-fused SOR+CC even more essential."),
        ("Closed-Set 30-Part Setting:", "Evaluates known industrial part IDs; open-set or novel-category generalization requires metric/prototype heads."),
        ("Pose-Calibrated CAD Audit:", "Our 30-CAD audit uses GT BOP poses to isolate pure geometric identifiability; pose-free CAD verification adds SE(3) registration uncertainty."),
        ("Single-View Occlusion Ceiling:", "Below 50% visibility (15.97% OA), single-view sampling cannot recover missing discriminative parts—motivating active next-best-view exploration."),
        ("Single-Frame CPU Bottleneck:", "Porting SOR+CC+FPS from CPU (13.24 ms) to a fused CUDA kernel is the highest-ROI systems upgrade."),
    ], size=11.8, space_after=8.0, bullet_color=CORAL)

    set_notes(s, """[EN] To make our study immediately useful for robotic and edge 3D perception engineers, Slide 14 distills five actionable engineering rules alongside five candid scope boundaries. The #1 systems takeaway: keep 64-point metric local geometry + SOR+CC cleaning, scale k_n with density if you ever go denser, switch to 2D silhouette fallback above 3.7 mm depth noise, and invest engineering effort in GPU-fusing SOR+CC rather than shrinking an already-1.72 ms neural network.
[CN] 我们将全部实验结论沉淀为 5 条可直接落地的三维感知工程准则，并坦诚界定了 4 项研究边界（真实可见掩码输入、闭集 30 类零件、基于真值姿态的纯几何可辨识审计、以及单视角 <50% 可见度的物理遮挡底线）。工程优化的最高 ROI 不在继续压缩 1.72 ms 的神经网络，而在把 13.24 ms 的 CPU 去噪前处理迁移为 GPU 融合算子。""")

    # =========================================================================
    # SLIDE 15: CONCLUSION & KEY TAKEAWAYS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "14 · Conclusion", "Five Core Takeaways of Task-Sufficient Geometry (TSG-3D)", 15)

    takeaways = [
        ("1", "Information Ladder Quantified (K=64)", "2D Rays 23.9% → 2D Silhouette 43.1% → Scale-Free 3D Geo 70.5% → Metric 3D Geo 76.99% (100% SO(3) agreement); dense 512-pt 2D (49.3%) still lags 16-pt 3D Geo (64.0%).", TEAL),
        ("2", "Sparse K=64 Beats Dense P_512 (+2.31 pp)", "247K 64-pt Compact Geo strictly outperforms 1.81M 512-pt DGCNN (74.68%, Scene CI [+0.81, +3.71]) and 512-pt Geo (72.71%), unified by normal-SNR scaling δθ ∝ σ√(K/k_n).", BLUE),
        ("3", "Raw 3D-FPS Fails Worse Than Random (−3.88 pp)", "CPU SOR+CC+FPS (13.24 ms) dominates single-frame latency over GPU forward (1.72 ms), yet skipping cleaning poisons local normals with flying pixels (+18.21 pp cleaning value).", CORAL),
        ("4", "Noise Resilience & 3.7 mm 2D Crossover", "Sparse K=64 beats dense K=512 by +18.12 pp at σ=2 mm noise; above σ≈3.7 mm, depth-blind 2D U_64 (43.15%) overtakes all 3D models; metric scale resists occlusion better than unit-sphere norm.", AMBER),
        ("5", "Coverage ≠ Contrastive Disambiguation", "13.9%–35.8% of correctly classified 64-pt clouds remain compatible with competing T-LESS CADs; Label-Free CGES hits 88.7% @ k=4 (vs. Saliency 10.9%), yet crashes zero-shot classification to 8.08%.", PURPLE),
    ]
    for i, (num, title, body, col) in enumerate(takeaways):
        ry = 1.15 + i * 1.14
        add_rect(s, 0.55, ry, 12.23, 1.00, LIGHT_BG, line=CARD_BORDER, rounded=True)
        add_rect(s, 0.55, ry, 0.64, 1.00, col, rounded=False)
        add_textbox(s, 0.55, ry + 0.22, 0.64, 0.56, num, size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s, 1.34, ry + 0.08, 11.2, 0.30, title, size=13.0, bold=True, color=NAVY)
        add_textbox(s, 1.34, ry + 0.38, 11.2, 0.56, body, size=11.0, color=DARK_TEXT)

    set_notes(s, """[EN] To conclude, TSG-3D provides five concrete, statistically verified takeaways on real single-view 3D industrial part recognition: (1) every rung of the 4-level information ladder separates cleanly; (2) 64-point compact geometry strictly beats 512-point dense references due to a first-principles normal-SNR scaling law; (3) uncleaned Raw 3D-FPS falls below random sampling; (4) sparse K=64 outperforms dense K=512 under depth noise while depth-blind 2D overtakes 3D above 3.7 mm; and (5) spatial coverage for neural recognition and contrastive evidence for CAD disambiguation are fundamentally distinct objectives. Thank you—we welcome your questions!
[CN] 总结全篇，TSG-3D 留下了五条经过 132 组实验与 20 场景聚类检验锤定的核心结论：四级信息阶梯定量剥离、64 点以少胜多反超 512 点高密参考并由法向信噪比定律统一解释、Raw 3D-FPS 飞点陷阱证实去噪不可省、2 mm 噪声下稀疏领先 +18.12 pp 且 3.7 mm 存在 2D 反超交叉点、以及均匀覆盖与对比消歧的本质张力。谢谢各位，欢迎老师和同学提问！""")

    # =========================================================================
    # SLIDE 16: APPENDIX — STATISTICAL SUMMARY & ANTICIPATED Q&A
    # =========================================================================
    s = prs.slides.add_slide(blank)
    add_header(s, "Appendix · Q&A Defense", "Key 20-Scene Cluster Paired Bootstrap CIs & Anticipated Professor Q&A", 16)

    add_styled_table(
        s, 0.55, 1.15, 12.23, 3.35,
        ["Key Controlled Comparison (N = 6,398 instances, S = 20 independent test scenes)", "Δ Macro (pp)", "Instance 95% CI", "20-Scene Cluster 95% CI", "Verdict"],
        [
            ["Compact Geo K=64 (cell) vs. DGCNN XYZ K=512 (noise)", "+2.31", "[+1.51, +3.10]", "[+0.81, +3.71]", "Strictly superior"],
            ["Compact Geo K=64 (noise) vs. DGCNN XYZ K=512 (noise)", "−0.05", "[−0.84, +0.76]", "[−1.01, +0.79]", "Strictly ε-sufficient"],
            ["Compact Geo K=64 (noise) vs. Compact Geo K=512 (noise)", "+1.92", "[+1.16, +2.69]", "[+0.53, +3.14]", "Sparse beats dense"],
            ["Compact Geo K=64 vs. Compact Geo K=128 (both cell_noise)", "+0.73", "[+0.09, +1.37]", "[+0.14, +1.32]", "Significant dip"],
            ["K=128 cell_noise_full vs. K=128 baseline (pool test)", "−0.01", "[−0.48, +0.47]", "[−0.49, +0.61]", "Falsifies starvation"],
            ["DGCNN+Geo K=64 (1.81M) vs. Compact Geo K=64 (248K)", "+0.30", "[−0.21, +0.82]", "[−0.28, +0.86]", "Null diff (7.3× smaller)"],
            ["Metric P_64 vs. Scale-Free P̂_64 (tri_ppf_local)", "+6.45", "[+5.72, +7.16]", "[+5.52, +7.54]", "Scale essential"],
            ["Raw 3D-FPS vs. Random (tri_ppf_local K=64, noise)", "−3.88", "[−4.92, −2.82]", "[−6.30, −1.54]", "Outlier trap proven"],
        ],
        [5.05, 1.25, 1.85, 2.08, 2.00],
        highlight_rows={0, 2, 7},
        font_size=9.5,
    )

    add_rect(s, 0.55, 4.68, 12.23, 2.25, LIGHT_BG, line=CARD_BORDER, rounded=True)
    add_textbox(s, 0.72, 4.76, 11.9, 0.28, "Rapid-Fire Q&A Defense Notes", size=12.0, bold=True, color=NAVY)
    add_bullets(s, 0.72, 5.06, 11.9, 1.82, [
        ("Q: Why not test K=2048 all-valid points?", "DGCNN XYZ already hits an exact zero-gain plateau from K=128 (74.68%) to K=512 (74.68%, Δ=−0.01 pp), while both xyz_local (−1.15 pp) and tri_ppf_local (−1.92 pp) already decline at K=512 due to fixed-k_n neighborhood contraction."),
        ("Q: Why not retrain tri_ppf_local directly on CGES points?", "CGES concentrates points on 4–8 isolated extreme regions; even if retrained, sparse k=12 neighborhoods collapse across disconnected landmarks, and CAD poses are unavailable at inference time. Decoupling CC-FPS recognition + CAD verification is strictly cleaner."),
        ("Q: Could triangle cosines be dropped to simplify the 9D descriptor?", "Yes! ppf_local (6D: triangle lengths + unsigned normal relations) gets 76.94% vs. tri_ppf_local 76.99% (Δ=+0.05 pp, Scene CI [−0.50, +0.53]), confirming unsigned normal relations carry almost the entire local geometric signal."),
    ], size=10.3, space_after=4.5, bullet_color=BLUE)

    set_notes(s, """[EN] Backup Q&A slide containing exact 10,000-resample instance and 20-scene cluster Paired Bootstrap 95% confidence intervals for all headline claims, plus concise answers to the three most likely technical questions from instructors.
[CN] 备用 Q&A 统计速查页：汇总全部 8 项核心结论的实例级与 20 场景聚类 95% 置信区间，以及针对“为何无需再跑 2048 点”“为何不在 CGES 点上重训网络”“三角形余弦特征能否精简”三个高频评委追问的标准应答。""")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved presentation ({len(prs.slides)} slides) -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "ME2503_TSG3D_Final_Presentation.pptx")
    args = p.parse_args()
    build_deck(args.repo_root, args.out)


if __name__ == "__main__":
    main()
