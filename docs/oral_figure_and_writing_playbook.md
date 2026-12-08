# Top-Venue Oral Figure Craft & Paper Narrative Playbook for TSG-3D

> **Reference Benchmark**: Distilled from the DMM Oral refactoring archive (`NeurIPS 2025 Best Paper` Bonnaire et al., `CVPR 2025 Oral` VA-VAE/LightningDiT & Infinity, `ICML 2025 Oral` TARFlow, `ICLR 2025 Oral` REPA), combined with the three-stage `ccf-visual-composer` (`P -> G0 -> G1`) workflow and `ccf-humanization` affirmative scientific prose standards.
> **Purpose**: Directly governs (1) this round's complete figure upgrade (native `.pptx` + GPT Image `P->G0->G1` → LibreOffice PDF → tight white-margin crop + Oral-grade Python plots) and (2) next round's Oral-level manuscript restructuring.

---

## 1. Oral Figure Craft: Lessons from CVPR / NeurIPS / ICML / ICLR Oral Exemplars

| Exemplar Venue & Paper | Signature Visual Design Device | Concrete Upgrade Rule Applied to TSG-3D |
| :--- | :--- | :--- |
| **NeurIPS 2025 Best Paper** (Bonnaire et al.) | Soft phase-transition bands + clean 3D conceptual manifold + raw visual snapshots directly below — **zero dense text tables inside Figure 1** | Replace our previous 5-column bullet-heavy `fig_vis0` with a **visual-first `fig1_intro_teaser`**: GPT-crafted 3D compression & dual-sufficiency studio illustration + 3 real T-LESS part tiles + minimal 3-card contrast strip + 6-axis performance radar. |
| **CVPR 2025 Oral** (VA-VAE / LightningDiT & Infinity) | **Single focal hero color** (deep royal teal/navy for Ours), all baselines receding into muted cool slate; expensive upper-bound/heavy baselines drawn as **gold dashed reference ceilings** with compact multiplier badges (`64× Smaller`, `7.3× Fewer Params`) | Unify every figure around one restrained palette (`Navy #0B3C5D`, `Royal Teal #0B6E69`, `Emerald #0E6251`, `Muted Slate #64748B`, `Amber #B95808`, `Crimson #9E2A2B`, `Gold #B7860B`), letting our 64-pt TSG-3D curve/bars own visual focus. |
| **ICML 2025 Oral** (TARFlow) | **Tile-and-geometry-driven Method Overview** where text occupies `< 15%` of area; real data transformations and compact 3D geometric sketches carry the pipeline, paired only with clean display equations | Build `fig2_method_overview.pptx` at exact double-column print width (`7.20 × 3.25 in`) with 3 spacious cards, GPT-crafted 3D 9D-triangle/PCA-normal and sister-CAD disambiguation illustrations, real T-LESS Voronoi tiles, crisp `STIX` equations, and zero bullet walls. |
| **ICLR 2025 Oral** (REPA) | **Large, uncluttered side-by-side visual filmstrips** where a non-expert sees the physical phenomenon in 5 seconds without reading equations | Build `fig3_lightweight_showcase.pptx` (3 iconic parts across `RGB -> CAD -> 2048 -> 64+9D ★ -> 16` + visual storage bars) and `fig4_qualitative_diagnostics.pptx` (2×2 visual quad: Raw 3D-FPS Outlier Trap, 30-CAD Sister Paradox vs. CGES, Normal-SNR Law, Heavy Occlusion). |

### Hard Typography & Layout Contract (Eliminates "Tiny Font / Cramped Box" Defects)
1. **Native Print-Scale Authoring (`7.20 in` double-column PPTX, `6.75 in` Python plots)**: Never draw on a `16 in` canvas that shrinks 2.4× in LaTeX. Author at `1:1` print scale so printed figure text is strictly **`8.0–10.5 pt`** — matching 9–10 pt LaTeX body text!
2. **100% Serif Harmony (`TeX Gyre Termes` / `Liberation Serif` + `STIXGeneral`)**: Zero sans-serif clash against the two-column Times manuscript.
3. **Visual Dominance (`> 80%` visual primitives / real T-LESS imagery / 3D illustrations, `< 18%` short labels)**: Every text box is capped at `1–2` ultra-short lines (3–6 words). Full explanation lives in the self-contained **conclusion-first caption**.
4. **Strict PPT → Cropped PDF Pipeline for Intro, Method & Qualitative Figures**:
   - Conceptual 3D illustrations generated via **3-stage image workflow (`P -> G0 -> G1`)** with pure white backgrounds and **zero baked-in garbled text**.
   - Assembled in native editable `.pptx` (`python-pptx`) alongside 600-DPI real T-LESS part/CAD crops and crisp `STIX` equations.
   - Converted headlessly via LibreOffice (`soffice --headless --convert-to pdf`) and tightly cropped of outer whitespace (`pdfcrop --margins 2` / exact vector cropbox) into crisp vector PDFs + 300-DPI PNG previews.

---

## 2. Oral Paper Narrative & Organizational Playbook (For Next-Round Manuscript Rewrite)

Distilled directly from the DMM Oral spec and the 4-venue Oral corpus:

1. **Five-Act Abstract Arc (160–190 words, Zero Number Clutter)**:
   - *Act 1 (Stakes)*: Textureless industrial 3D part recognition from single-view cluttered depth demands tiny on-device payloads and fast inference.
   - *Act 2 (Blind Spot)*: Standard point-cloud pipelines conflate depth, physical scale, sampling density, and local surface geometry while assuming that high test accuracy implies physical shape disambiguation.
   - *Act 3 (Scientific Question & Discovery)*: **We** isolate each geometric factor along a controlled four-level ladder on real cluttered T-LESS scenes and discover a sharp **dual sufficiency boundary**: 64 cleaned metric coverage points (`384 B fp16`) suffice to beat dense 512-point backbones, yet leave a large fraction of correctly classified parts geometrically compatible with competing sister CADs.
   - *Act 4 (Method & Mechanism)*: **We** pair outlier-clean Voronoi coverage (`SOR+CC+FPS` + `cell_noise`) with an exact $\mathrm{SO}(3)$-invariant 9D triangle+PCA-normal descriptor in a compact 247K EdgeConv network, explain why denser clouds degrade under sensor noise via the **Normal-SNR scaling law**, and introduce submodular **CGES** for CAD-level disambiguation.
   - *Act 5 (Headline Impact)*: Highlight only 2–3 landmark takeaways (`76.99%` macro beating 512-pt DGCNN at `64×` smaller payload and `7.3×` fewer parameters; `88.7%` unique 30-CAD disambiguation at `k=4` vs. `10.9%` gradient saliency) without cramming decimal `±` tables into prose.
2. **Warm, Authoritative First-Person Plural (`we / us / our`) & Zero Defensive Framing**:
   - Replace passive technical-report phrasing (*"Experiments are conducted..."*) and defensive negations (*"rather than..."*, *"we do not claim..."*) with direct affirmative scientific reasoning (*"We begin by asking..."*, *"This normal-SNR trade-off explains why..."*).
3. **Six-Section Oral Flow**:
   - `1. Introduction` (with cross-column `Figure 1` teaser + 3 crisp, mechanism-anchored contributions)
   - `2. Method` (with cross-column `Figure 2` method overview + exact problem setup, 4-level ladder, 9D $\mathrm{SO}(3)$ invariance proof, Normal-SNR derivation, and submodular CGES guarantee)
   - `3. Experiments` (visual gallery `Figure 3` + quantitative suites `Figures 5–7` + mechanism diagnostics `Figure 4` + clean bold-best/shaded-ours Tables + *Actionable Design Principles for Sparse 3D Perception*)
   - `4. Related Work` (concise thematic synthesis)
   - `5. Conclusion` (principles, physical boundaries, and multi-view extensions)
   - `Appendix` (hyperlinked mini table of contents + 30-part CAD gallery + full 132-run protocol ledger)
4. **Conclusion-First Self-Contained Captions**:
   - Every figure caption starts with a **bold 1-sentence scientific conclusion**, followed by concise `(a) -> (b) -> (c)` signposting so an outside reviewer understands the whole paper solely by flipping through the figures.

---

## 3. Seven-Figure Oral Master Plan for TSG-3D

| Figure | Pipeline | Exact Print Size | Primary Visual Story (30-Second Takeaway) |
| :--- | :--- | :--- | :--- |
| **Fig. 1** (`fig1_intro_teaser.pdf`) | GPT Image (`P->G0->G1`) + `.pptx` → `soffice` → crop | `7.20 × 3.45 in` | 64× compression (`2,048 -> 64 pts, 384 B`) beats 512-pt DGCNN while revealing the classification vs. CAD-disambiguation split + 6-axis performance radar. |
| **Fig. 2** (`fig2_method_overview.pdf`) | GPT Image (`P->G0->G1`) + `.pptx` → `soffice` → crop | `7.20 × 3.25 in` | 3-stage pipeline: Clean Voronoi Coverage → Exact $\mathrm{SO}(3)$ 9D Triangle+PCA-Normal Descriptor & 247K EdgeConv → Submodular CGES 30-CAD Disambiguation. |
| **Fig. 3** (`fig3_lightweight_showcase.pdf`) | Real 600-DPI renders + `.pptx` → `soffice` → crop | `7.20 × 3.25 in` | Visual proof of lightweighting across 3 iconic real T-LESS parts (`RGB -> CAD -> 2048 -> 64+9D ★ -> 16`) + proportional payload & parameter bars. |
| **Fig. 4** (`fig4_qualitative_diagnostics.pdf`) | Real 600-DPI renders + `.pptx` → `soffice` → crop | `7.20 × 3.45 in` | 2×2 real visual diagnostics: (a) Raw 3D-FPS Outlier Trap, (b) Sister-CAD Paradox & CGES vs. Saliency, (c) Normal-SNR Law ($\sigma=2\text{ mm}$), (d) Heavy Occlusion. |
| **Fig. 5** (`fig5_ladder_and_density_oral.pdf`) | Python serif vector (`TeX Gyre Termes` + `STIX`) | `6.75 × 2.75 in` | 4-level geometric information ladder (`43.2% -> 59.2% -> 71.1% -> 77.0%`) + budget sufficiency curve peaking at `K=64`. |
| **Fig. 6** (`fig6_cost_and_robustness_oral.pdf`) | Python serif vector (`TeX Gyre Termes` + `STIX`) | `6.75 × 2.75 in` | Accuracy–Throughput Pareto frontier, isotropic depth-noise Normal-SNR divergence (`+18.1 pp` at `2 mm`), and real visibility cliff (`90.4% -> 16.0%`). |
| **Fig. 7** (`fig7_disambiguation_and_selectors_oral.pdf`) | Python serif vector (`TeX Gyre Termes` + `STIX`) | `6.75 × 2.75 in` | 30-CAD disambiguation curves (`CGES 88.7%` vs. `Saliency 10.9%`), selector outlier-trap ablation, and top per-class geometric gains. |
