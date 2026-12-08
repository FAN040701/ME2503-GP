# Original Top-Venue Oral Figure Craft & Paper Narrative Playbook for TSG-3D (v2)

> **Direct Original Corpus Inspected**:
> - **CVPR 2025 Best Paper**: *VGGT: Visual Geometry Grounded Transformer* (Wang et al.) — Fig. 1 (borderless hero 3D panorama), Fig. 2 (open pure-white pastel-block architecture flow with hairline arrows), Fig. 3 (clean open-canvas visual comparison grid).
> - **NeurIPS 2024 Best Paper**: *Visual Autoregressive Modeling (VAR)* (Tian et al.) — Fig. 2 (floating pastel isometric concept panels, zero dark cages), Fig. 3 (airy cool-mist `#F1F5F9` plot canvas with white gridlines, open spines, and single pastel highlight badge).
> - **NeurIPS 2025 Best Paper / Oral**: *1000-Layer Networks for Self-Supervised RL* (Wang et al.) — Fig. 1 (monochromatic glacial-to-ocean blue scaling curves), Fig. 2 (airy sky-periwinkle rounded vertical layer pills with thin rounded skip connectors).
> - **ICCV 2025**: *BrickGPT* (Pun et al.) — Fig. 1–2 (clean open white studio gallery with soft matte 3D parts and balanced visual density).
> - **ICLR 2024 Oral**: *Vision Transformers Need Registers* (Darcet et al.) — Fig. 1 & Fig. 3 (borderless high-contrast qualitative strip with minimal floating labels).
> - **ECCV 2024 Oral**: *Minimalist Vision* (Klotz & Nayar) — Fig. 1 (ultra-clean sparse sensing schematic).

---

## 1. Visual Design Philosophy: Fresh, Airy, Borderless & Bespoke to 3D Geometry

1. **Zero Box-Inside-Box Clutter**: Abandon dark header banners, thick outer rectangular cages, and chunky block chevrons. Place modules directly on a **pure white `#FFFFFF` canvas**, using only ultra-soft whisper-pastel background washes (`#F3F8FF` sky mist, `#EFFBF8` mint mist, `#F5F3FF` lavender mist, `#FFF7F2` apricot mist) and delicate `0.6 pt` cool-slate hairline connectors (`#64748B`).
2. **Fresh Luminous "Nordic Sky & Mint" Palette**:
   - **Hero Accent (TSG-3D 64-pt & 9D Geo)**: Fresh Ocean-Mint `#0EA5A0` (soft fill `#E6FAF7`, highlight `#14B8A6`)
   - **Structural 3D / Metric Accent**: Clear Cerulean Sky `#3B82F6` (soft fill `#EDF4FF`, light `#93C5FD`)
   - **Contrast / Sister-CAD / Outlier**: Luminous Coral-Peach `#EE6C4D` (soft fill `#FFF1ED`, light `#FCA593`)
   - **Disambiguation Stars / Reference Ceiling**: Warm Honey-Gold `#E6A229` (soft fill `#FFF9E8`, light `#FCD34D`)
   - **Secondary Accent (Encoder / Saliency)**: Soft Periwinkle `#7B6CF6` (soft fill `#F3F1FF`, light `#C4B5FD`)
   - **Neutral Typography & Hairlines**: Cool Slate Charcoal `#2D3A4A`, Muted Slate `#64748B`, Whisper Divider `#E2E8F0`.
3. **Uniform Visual Density & Deliberate Alignment**:
   - Every region carries balanced visual weight—no overcrowded blocks beside large empty voids.
   - All connectors are strictly horizontal/vertical or gentle smooth curves aligned to shape midpoints with crisp open/small arrowheads.
4. **Editorial Minimalist Quantitative Plots (VAR & 1000-Layer RL Style)**:
   - Whisper-mist plot panel (`#F8FAFC`) with crisp **pure white gridlines (`#FFFFFF`)**, top & right spines removed, thin cool-gray left & bottom spines (`#94A3B8`), soft bar/curve contrast, zero harsh black frames, and `TeX Gyre Termes + STIX` serif typography at exact 1:1 double-column print scale (`6.75–7.20 in`, `8.0–10.0 pt`).

---

## 2. Bespoke 7-Figure Blueprint (100% Native to TSG-3D)

| Figure | Original Inspiration | Pipeline | Bespoke TSG-3D Structure |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (`fig1_intro_teaser.pdf`) | VGGT Fig. 1 + VAR Fig. 2 | GPT Image (`P->G0->G1`) + `.pptx` → `soffice` → crop (`7.20 × 3.18 in`) | Top: borderless full-width 64× compression & dual-sufficiency 3D visual flow anchored to real `Obj 27` input; Bottom: even 4-panel horizontal Geometric Information Ladder strip (`43.1% → 59.2% → 71.1% → 77.0%`) on real `Obj 18`. |
| **Fig. 2** (`fig2_method_overview.pdf`) | VGGT Fig. 2 + 1000-Layer RL Fig. 2 | GPT Image (`P->G0->G1`) + `.pptx` → `soffice` → crop (`7.20 × 2.86 in`) | Open-canvas 4-stream pastel flow: (1) Clean Coverage & Voronoi, (2) 9D $\mathrm{SO}(3)$ Local Geometry + equations, (3) 1000-Layer-RL-style Compact EdgeConv pill stack with skip arc, (4) CGES 30-CAD Disambiguation cutaway + dual verdict. |
| **Fig. 3** (`fig3_lightweight_showcase.pdf`) | VGGT Fig. 3 + BrickGPT Fig. 1 | 600-DPI renders + `.pptx` → `soffice` → crop (`7.20 × 2.95 in`) | Borderless museum gallery of 3 real T-LESS parts (`Obj 25 / 18 / 29`) across 5 scales (`RGB → CAD → 2,048 → 64+9D mint wash → 16`) + clean open-spine footprint & accuracy comparison bars. |
| **Fig. 4** (`fig4_qualitative_diagnostics.pdf`) | ViT Registers Fig. 1 + VGGT Fig. 3 | 600-DPI renders + `.pptx` → `soffice` → crop (`7.20 × 3.22 in`) | Clean hairline-divided 2×2 open quad: (a) Raw 3D-FPS Outlier Trap, (b) 30-CAD Sister Paradox & CGES, (c) Normal-SNR Law ($\sigma=2\text{ mm}$), (d) Heavy Single-View Occlusion. |
| **Fig. 5** (`fig5_ladder_and_density_oral.pdf`) | VAR Fig. 3 + 1000-Layer RL Fig. 1 | Python editorial serif (`6.75 × 2.55 in`) | Whisper-mist canvas with white grids: (a) Horizontal Geometric Ladder with soft honey-gold DGCNN ceiling; (b) Smooth budget sufficiency curve peaking inside soft mint `K=64` band. |
| **Fig. 6** (`fig6_cost_and_robustness_oral.pdf`) | VAR Fig. 3 + 1000-Layer RL Fig. 1 | Python editorial serif (`6.75 × 2.52 in`) | (a) Clean Pareto scatter with shaded mint optimal corner; (b) Normal-SNR collapse curves (`+18.1 pp @ 2 mm`); (c) Airy pastel gradient visibility cliff. |
| **Fig. 7** (`fig7_disambiguation_and_selectors_oral.pdf`) | VAR Fig. 3 + 1000-Layer RL Fig. 1 | Python editorial serif (`6.75 × 2.52 in`) | (a) 30-CAD CGES disambiguation curve (`88.7%` vs `10.9%`); (b) Selector outlier-trap bars (`−3.9 pp`); (c) Fresh mint-to-sky gradient top-8 per-class geometric gains. |

---

## 3. Oral Paper Narrative Principles (Next Round)
1. **Five-Act Abstract Arc (160–190 words)**: Problem stakes → standard blind spot → controlled 4-level scientific question & dual-sufficiency discovery → clean coverage + 9D $\mathrm{SO}(3)$ geometry + Normal-SNR + CGES → 2–3 landmark quantitative takeaways without decimal clutter.
2. **Direct First-Person Plural (`we / us / our`) & Zero Defensive Prose**: Positive, mechanistic causal storytelling anchored directly to visual evidence in Figures 1–7.
3. **Six-Section Oral Structure**: `Introduction` (Fig. 1) → `Method` (Fig. 2) → `Experiments` (Figs. 3–7 + clean Tables + *Actionable Sparse-3D Principles*) → `Related Work` → `Conclusion` → `Appendix` (linked mini-ToC + 30-part CAD gallery).
