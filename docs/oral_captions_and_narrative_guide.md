# Oral Figure Titles, Self-Contained Captions & Visual-First Narrative Guide (TSG-3D)

> **Usage**: Directly pairs each of our 7 redesigned Oral figures (`figures/oral/fig1..fig7.pdf`) with a **conclusion-first bold caption** and the matching **first-person Oral prose guidance** for next round's manuscript update. A non-expert reviewer who flips only through Figures 1–7 and their captions can absorb the entire problem, mechanism, compression result, and geometric disambiguation discovery without reading a single paragraph of body text.

---

## Figure 1 — Introduction Teaser (`figures/oral/fig1_intro_teaser.pdf`)

- **Recommended Placement**: Top of Page 1 (`\begin{figure*}[t]`, spanning full `6.75 in` width).
- **Conclusion-First Oral Caption**:
  > **Figure 1: Sixty-four clean metric points with 9D local geometry (`384 B` fp16) surpass heavy 512-point networks on cluttered industrial recognition, yet expose a sharp split between classification sufficiency and CAD disambiguation.** *(a)* Compressing a cluttered single-view PrimeSense depth scan (`2,048` pts, `24.6 KB`, `Obj 27` shown) by `64×` via outlier pruning (`SOR+CC`) and farthest-point coverage yields a sparse 64-point geometric skeleton with local PCA surface normals (`384 B`) that reaches `77.0%` macro accuracy across 30 textureless T-LESS parts (`247K` params, `+2.3 pp` over `DGCNN-512`). Yet auditing the same 64 points against all 30 CAD models exposes sister-part ambiguity (`35.8%` `q95`), which `4` submodular `CGES` evidence stars resolve to `88.7%` unique identification. *(b)* Along a controlled four-level geometric ladder on identical single-view input (`Obj 18`, `K = 64`), adding 3D depth relief (`+16.0 pp`), physical millimeter scale (`+11.9 pp`), and exact $\mathrm{SO}(3)$-invariant 9D local relations (`+5.9 pp`) lifts macro accuracy cleanly from `43.1%` (2D silhouette) to `77.0%` (`TSG-3D`).
- **Matching Introduction Narrative Adjustment**:
  - Open directly with the physical tension (*"How few 3D points suffice to recognize a textureless industrial part in clutter — and does recognizing it mean we have geometrically disambiguated it?"*) and point straight to **Figure 1a–b** in the first column so readers grasp both the `64×` dual-sufficiency discovery and the additive four-level ladder before any mathematical notation appears.

---

## Figure 2 — Method Overview (`figures/oral/fig2_method_overview.pdf`)

- **Recommended Placement**: Top of Section 2 (`Method`, `\begin{figure*}[t]`).
- **Conclusion-First Oral Caption**:
  > **Figure 2: End-to-end `TSG-3D` architecture coupling outlier-clean Voronoi coverage, exact $\mathrm{SO}(3)$-invariant 9D local geometry, a compact multi-scale EdgeConv backbone, and submodular 30-CAD disambiguation.** **(1) Clean Coverage:** Statistical and connected-component filtering (`SOR+CC`) strips mask-border flying pixels before 3D-FPS compresses each scan to `64` metric anchors (`24.6 KB → 384 B`); Voronoi cell augmentation resamples one neighbor per cell from the `512`-point pool (`+2.36 pp`). **(2) Exact $\mathrm{SO}(3)$ 9D Geometry:** Each 16-NN edge $(p_i, p_j)$ combines six metric centroid–edge triangle invariants $\mathbf{f}^{\mathrm{tri}}_{ij}$ with three unsigned 12-NN PCA normal relations $\mathbf{f}^{\mathrm{ppf}}_{ij}$ (`100%` $\mathrm{SO}(3)$-invariant). **(3) Compact Net:** Three residual-fused EdgeConv layers (`32 → 64 → 128`, `247K` params, `0.94 MB`) predict the 30 classes at `77.0%` macro and `0.033 ms/inst`. **(4) CAD Disambiguation:** Submodular `CGES` maximizes competing-CAD exclusion $F(E)$ with a greedy $(1-1/e)$ guarantee, separating uniform recognition coverage (`64` pts, `77.0%`) from minimal boundary disambiguation (`4★`, `88.7%` unique; zero-shot classification crashes `77% → 8.0%`).
- **Matching Method Narrative Adjustment**:
  - Structure Section 2 to mirror the four open pastel streams in Figure 2 (`2.1 Outlier-Clean Voronoi Coverage`, `2.2 Exact SO(3)-Invariant 9D Local Geometry & Compact Backbone`, `2.3 Submodular Contrastive Geometric Evidence Selection`), anchoring equations directly to the visual symbols `$o, p_i, p_j, n_i, n_j$`.

---

## Figure 3 — Real Part Compression Filmstrip (`figures/oral/fig3_lightweight_showcase.pdf`)

- **Recommended Placement**: Opening of Section 3 (`Experiments`, `\begin{figure*}[t]`), visually demonstrating our lightweighting effect before quantitative tables.
- **Conclusion-First Oral Caption**:
  > **Figure 3: Visual progression of `64×–128×` geometric compression on real cluttered T-LESS industrial parts at identical physical scale.** *(a)* Three representative parts spanning distinct geometries (`Obj 25` switch box `+21.1 pp` over XYZ, `Obj 18` cylindrical flange `+11.6 pp`, `Obj 29` stepped enclosure `95.6%`) shown from real PrimeSense RGB+Mask and camera-pose CAD reference through dense `2,048`-point clouds (`24.6 KB`), our highlighted **`64`-point + 9D local normal/graph operating point (`384 B` fp16, emerald dashed column)**, down to ultra-sparse `16`-point skeletons (`192 B`, `64.0%` macro). *(b)* Log-scale payload compression (`24.6 KB -> 384 B`) and model-size comparison showing `TSG-3D-64` (`0.94 MB`, `77.0%`) outperforming `7.3×` heavier `DGCNN-512` (`6.9 MB`, `74.7%`).
- **Matching Experiments Opening Adjustment**:
  - Replace dense text descriptions of point budgets with a 3-sentence visual walkthrough of Figure 3 so readers immediately feel what `384 B` of 3D geometry looks like on real industrial hardware.

---

## Figure 4 — Qualitative Mechanism Proofs (`figures/oral/fig4_qualitative_diagnostics.pdf`)

- **Recommended Placement**: Mid-to-late Section 3 (`Mechanism & Failure Diagnostics`, `\begin{figure*}[t]`).
- **Conclusion-First Oral Caption**:
  > **Figure 4: Real-scene qualitative proofs of the four core geometric mechanisms governing sparse 3D recognition.** *(a) Raw 3D-FPS Outlier Trap (`−3.88 pp`):* On cluttered `Obj 26`, maximizing pairwise distance snaps `22/64` raw FPS points (coral stars) onto mask-border flying pixels, causing misclassification (`Obj 25`), whereas `SOR+CC+FPS` keeps `0/64` outliers and recovers `Obj 26`. *(b) 30-CAD Sister Paradox (`τ = 5 mm`):* On `Obj 01` (teal) overlaid with sister `Obj 02` (coral ghost), all `64` coverage points (`q95 = 3.3 mm`) and `Top-8` gradient-saliency diamonds (`1.9 mm`) fail to exclude `Obj 02`, while `CGES-LabelFree` pins golden stars directly onto the non-overlapping top rim (`6.6 mm`, `0/29` ambiguous). *(c) Normal-SNR Law (`σ = 2 mm`):* Under identical sensor jitter, sparse `K = 64` retains wide 12-NN physical neighborhoods and coherent normals (`65.4%`), whereas dense `K = 512` shrinks neighbor span and triggers spiky normal collapse (`47.3%`, `−18.1 pp`). *(d) Heavy Single-View Occlusion:* With only `34%` of `Obj 22` visible, missing 3D structure drives misclassification (`Obj 14`) and explains the `90.4% -> 16.0%` visibility cliff.
- **Matching Mechanism Narrative Adjustment**:
  - Present each mechanism as a crisp **"Phenomenon → Physical Cause → Quantitative Consequence"** triad anchored directly to Panels (a)–(d), eliminating repetitive defensive prose.

---

## Figure 5 — Geometric Information Ladder & Density Sufficiency (`figures/oral/fig5_ladder_and_density_oral.pdf`)

- **Recommended Placement**: Section 3.1 (`Controlled Geometric Information Ladder & Budget Sufficiency`).
- **Conclusion-First Oral Caption**:
  > **Figure 5: Depth relief, metric scale, and 9D local relations deliver clean additive gains, while point density peaks sharply at `K = 64`.** *(a)* Along the controlled `K = 64` ladder from identical single-view observations, adding 3D depth relief (`+16.0 pp`), physical millimeter scale (`+11.9 pp`), and exact $\mathrm{SO}(3)$-invariant 9D local relations (`+5.9 pp`) lifts macro accuracy from `43.1%` (2D silhouette) to `77.0%` (`247K` params), matching `7.3×` heavier `DGCNN+Geo` (`77.3%`, gold dashed ceiling). *(b)* Across budgets `K ∈ [16, 512]`, `TSG-3D` peaks at `K = 64` (`384 B`), surpassing `512`-point `DGCNN` (`+2.3 pp`) while denser `K = 512` local geometry degrades from shrinking 12-NN normal span.

---

## Figure 6 — Inference Pareto, Normal-SNR Collapse & Occlusion Cliff (`figures/oral/fig6_cost_and_robustness_oral.pdf`)

- **Recommended Placement**: Section 3.2 (`System Efficiency & Physical Failure Boundaries`).
- **Conclusion-First Oral Caption**:
  > **Figure 6: `TSG-3D-64` occupies the accuracy–throughput Pareto frontier and reveals two physical boundaries: sensor noise and single-view visibility.** *(a)* On H100 batch-64 inference, `TSG-3D-64` (`0.033 ms/inst`, `77.0%`) sits strictly in the top-left optimal corner, running `8.0×` faster than `DGCNN-512` (`0.261 ms`). *(b)* Under isotropic Gaussian depth noise, `K = 64` outperforms `K = 512` by `+18.1 pp` at `σ = 2 mm` (confirming $\delta\theta \propto \sigma\sqrt{K/k_n}$) before crossing the depth-blind 2D silhouette baseline (`43.1%`) near `σ ≈ 3.7 mm`. *(c)* Stratified by ground-truth BOP visibility, instance accuracy drops monotonically from `90.4%` (`visib ≥ 0.90`) to `16.0%` (`visib < 0.50`).

---

## Figure 7 — 30-CAD Disambiguation, Selector Trap & Per-Class Gains (`figures/oral/fig7_disambiguation_and_selectors_oral.pdf`)

- **Recommended Placement**: Section 3.3 (`30-CAD Physical Disambiguation & Ablations`).
- **Conclusion-First Oral Caption**:
  > **Figure 7: Submodular `CGES` resolves 30-CAD sister ambiguity with four points, outlier cleaning prevents a `−3.9 pp` FPS trap, and 9D geometry yields up to `+21.1 pp` on complex parts.** *(a)* Across all `6,398` real test instances (`τ = 5 mm`), `CGES-LabelFree` achieves `88.7%` complete disambiguation at `k = 4`—matching the oracle and eclipsing gradient saliency (`10.9%`). *(b)* Under matched `noise` training at `K = 64`, `Raw 3D-FPS` drops `−3.9 pp` below uniform random (`56.4%` vs. `60.3%`) due to border outliers, whereas `SOR+CC+FPS` reaches `74.6%` (`77.0%` with Voronoi `cell_noise`). *(c)* Per-class 9D geometric gains over `XYZ` concentrate on multi-feature housings and sister families (`Obj 25`: `+21.1 pp`, `Obj 22`: `+17.3 pp`, `Obj 27`: `+16.8 pp`).
