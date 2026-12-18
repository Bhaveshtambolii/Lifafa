# Lifafa — TileBac Outer Membrane Continuity & Gap Measurement

Lifafa extends the [TileBac Membrane Continuity Hackathon](https://github.com/Sireesiru/TileBac-Membrane-Continuity-Hackathon/tree/0c31dc2edc0959ba440331ce800de4b5ffb21dbe) benchmark toward automated, reproducible quantification of predicted outer membrane (OM) interruptions in ultralow-dose cryo-EM images of bacterial cell envelopes.

Building on the TileBac team's test-set continuity baseline, Lifafa replaces experimental minimum-spanning-tree (MST) gap distances with **ordered cyclic-contour measurements**, adds **whole-outline coverage (uncovered membrane percentage)**, **frame- and pole-relative gap localization**, **cross-model bridging audits** across five segmentation architectures, **synthetic geometry controls**, and **self-contained offline HTML viewers**.

> [!IMPORTANT]
> **Prediction discontinuity is NOT a confirmed biological membrane break.**
> Lifafa measures geometric interruptions and uncovered lengths in *predicted segmentation masks* relative to ground-truth (GT) outlines. Reproducing a gap measurement verifies geometry on a predicted mask; it does **not** prove the model or tool detects genuine physical membrane damage. Observed discontinuities may arise from model prediction misses, low cryo-EM contrast or noise, image truncation/tiling artifacts, or candidate biological envelope disruption.

---

## Visual Overview & Interactive Review

For hands-on inspection, start with an enlarged crop where models disagree, compare the predicted tip-to-tip chord against the reference-contour arc, and then inspect the full tile and whole-outline missing percentage in the offline HTML reviewer.

<br>

![SAM3 spans 12 of 13 selected YOLO gaps](results/figures/fig2_gap_measurements.png)

*Figure 2 (`results/figures/fig2_gap_measurements.png`): Enlarged cryo-EM crops (`YOLO26-81-3`, `YOLO26-44-4`, `YOLOv11-75-1`, `YOLOv11-110-1`) comparing predicted tip separation (yellow) and reference-contour arc (pink), alongside reference arc lengths (nm), review flags, and SAM3 12-px corridor bridging across all 13 selected YOLO intervals.*

<br>

### Offline Interactive Viewers

Download the HTML files and open them locally in any modern browser. Both run completely offline with embedded examples (GitHub's static file preview cannot execute interactive HTML).

| Viewer | File | Recommended Walkthrough |
|---|---|---|
| **Gap Review** | [interactive/Lifafa-Gap-Review.html](interactive/Lifafa-Gap-Review.html) | Select one of the 13 intervals, inspect the enlarged crop and cross-model disagreement, open the full tile to compare straight tip chord vs. reference contour arc, then switch to **Missing percentage**. |
| **Envelope Showcase** | [interactive/Lifafa-Envelope-Showcase.html](interactive/Lifafa-Envelope-Showcase.html) | Explore three previously computed v1.9 native-tile examples illustrating inner-to-outer membrane spacing, curvature, and withheld readings (separate images and units from the v2.2 1024-px benchmark). |

---

## Scientific Background & TileBac Continuity Baseline

### Objective

The broader TileBac Membrane Continuity project investigates whether predicted inner membrane (IM) and outer membrane (OM) structures are recovered continuously in ultralow-dose cryo-EM montage tiles, and works toward separating observed prediction discontinuities into four categories:

1. **Candidate biological membrane break**
2. **Model prediction miss** (model fails to segment visible membrane pixels)
3. **Uncertain or low-contrast region** (high noise / low SNR)
4. **Tiling or truncation artifact** (artificial boundaries along tile edges)

### Baseline Continuity Protocol (`11_boundary_continuity.py`)

Evaluation uses the **COCO test set only** (`57` GT inner membranes and `57` GT outer membranes across `52` test tiles per resolution). For each GT IM or OM instance:

1. Same-class raw test predictions with confidence score $\ge 0.5$ are considered.
2. The candidate prediction with the highest **5-pixel boundary-band IoU** is selected.
3. The matched prediction mask is separated into **8-connected components**.
4. Components whose boundary band intersects the GT boundary band are retained as GT-associated components; detached prediction islands unrelated to the GT membrane are ignored.

A membrane prediction is classified as:

- **Continuous:** exactly **1** GT-associated prediction component.
- **Discontinuous:** **> 1** GT-associated prediction components.
- **Missing / unmatched:** **0** matched or GT-associated components (counted as discontinuous).

A continuous but spatially displaced prediction remains continuous; localization error is evaluated separately.

$$\text{Prediction Continuity Rate (\%)} = \frac{\text{Number of GT membranes recovered as 1 connected component}}{\text{Total number of GT membranes}} \times 100$$

### Full Baseline Model Continuity Table (Test Set: 57 IM & 57 OM)

Source: [results/11_boundary_continuity.csv](results/11_boundary_continuity.csv) (from the TileBac team's unified evaluation baseline).

| Model | Resolution (px) | IM Continuous (%) | OM Continuous (%) | Mean OM Membrane Components |
|---|---:|---:|---:|---:|
| YOLOv11 | 640 | 96.49% | 64.91% | 1.60 |
| YOLOv11 | 1024 | 91.23% | 70.18% | 1.49 |
| YOLO26 | 640 | 92.98% | 50.88% | 2.16 |
| YOLO26 | 1024 | 96.49% | 80.70% | 1.30 |
| U-Net | 640 | 96.49% | 96.49% | 0.96 |
| U-Net | 1024 | 96.49% | 96.49% | 0.96 |
| Detectron2 | 640 | 92.98% | 94.74% | 0.95 |
| Detectron2 | 1024 | 87.72% | 85.96% | 0.86 |
| SAM3 | 640 | 92.98% | 92.98% | 0.96 |
| SAM3 | 1024 | 96.49% | 98.25% | 0.98 |

**Baseline takeaway:** Inner-membrane continuity is high across architectures (87.72%–96.49%), whereas outer-membrane continuity exhibits strong architecture and resolution dependence. YOLO models fragment the OM substantially more often—particularly at 640 px (e.g., YOLO26 OM continuity rises from 50.88% at 640 px to 80.70% at 1024 px)—while U-Net achieves 96.49% at both resolutions and SAM3 reaches 98.25% OM continuity at 1024 px.

<br>

![YOLOv11 640-pixel test-set OM continuity example](results/12_YOLOv11_continuity_example.png)

*Baseline visualization (`results/12_YOLOv11_continuity_example.png`): Representative YOLOv11 640-px OM fragmentation showing (a) ground-truth OM, (b) YOLOv11 prediction, (c) retained 8-connected components, and (d) experimental MST gap distance (19.3 nm).*

<br>

### Why Lifafa Replaces MST Gap Estimation

In [code/11_boundary_continuity.py](code/11_boundary_continuity.py), initial gap counts and lengths were estimated with a minimum spanning tree (MST) over disconnected component centroids/boundaries. Visual audit showed two fundamental issues with MST distances:

- **Broken cyclic topology:** An MST is acyclic and cannot preserve the closed, ordered perimeter of a bacterial envelope, causing it to omit biologically relevant missing arcs or connect across the cell interior.
- **Tile-edge truncation:** Clipped cells at tile borders have artificial straight closure segments in closed GT polygons that distort raw perimeter and gap estimates.

Lifafa v2.2 ([code/14_gap_length.py](code/14_gap_length.py)) resolves these geometric failure modes on the 1024-px OM benchmark via cyclic polygon projection, explicit border clipping, cross-model corridor bridging, and exact analytic coverage.

---

## Lifafa v2.2 Methodology & Equations

All 1024-px physical conversions use the pinned TileBac grid calibration from [code/11_boundary_continuity.py](code/11_boundary_continuity.py):

$$\alpha = 4.256\;\text{nm/px}$$

### 1. Ordered Cyclic-Contour Gap Lengths

Let the GT outer membrane outline be parameterized as a closed piecewise-linear curve $\gamma : [0, L) \to \mathbb{R}^2$ of total perimeter $L$. Each GT-associated prediction pixel center $\mathbf{x}_i \in \mathbb{R}^2$ with component label $c_i$ is orthogonally projected onto $\gamma$, yielding arc coordinate $s_i \in [0, L)$ and normal offset $d_i = \|\mathbf{x}_i - \gamma(s_i)\|_2$.

Retaining pixels within support radius $d_i \le r$ (primary $r = 12\;\text{px}$; sensitivity checked at $r \in \{8, 16\}\;\text{px}$) and ordering them cyclically along $s$, any unsupported run between consecutive projected pixels $(i, h)$ belonging to **distinct components** ($c_i \ne c_h$) with cyclic separation $\ge 2\;\text{px}$ defines a candidate gap interval with three complementary lengths:

$$d_{\text{tip}} = \|\mathbf{x}_h - \mathbf{x}_i\|_2 \qquad\text{(predicted tip-to-tip chord)}$$

$$L_{\text{arc}} = (s_h - s_i) \bmod L \qquad\text{(reference-contour arc length)}$$

$$d_{\text{ref}} = \|\gamma(s_h) - \gamma(s_i)\|_2 \qquad\text{(reference-projected chord)}$$

Only $L_{\text{arc}}$ and $d_{\text{ref}}$ share identical endpoints on $\gamma$, so $L_{\text{arc}} \ge d_{\text{ref}}$ holds identically; $d_{\text{tip}}$ reflects actual predicted mask tips and can differ when predicted tips are offset from $\gamma$.

### 2. Candidate Screening & Exploratory Selection Funnel

1. **Initial screen ($r = 12\;\text{px}$):** Across 25 fragmented YOLO predictions (17 unique OM annotations at 1024 px), **72** unsupported runs were $\ge 2\;\text{px}$ long.
2. **Quality & length screen:** Require distance to tile border $> 5\;\text{px}$, upper arc limit $L_{\text{arc}} \le 50\;\text{px}$, and bilateral flank support (same component present in every 2-px bin across $[1, 3), [3, 5), [5, 7)\;\text{px}$ behind each endpoint). **20** short candidates passed ([results/14_gap_review_all20.csv](results/14_gap_review_all20.csv)); **18** additional candidates failed *only* the $50\;\text{px}$ upper arc limit ([results/14_long_intervals.csv](results/14_long_intervals.csv)).
3. **Exploratory review exclusions (7 of 20 removed):**
   - `1` radius-sensitive across $r \in \{8, 16\}\;\text{px}$ (`YOLO26-33-2`)
   - `2` within $12\;\text{px}$ of the tile frame (`YOLO26-86-2`, `YOLOv11-33-1`)
   - `3` with $\min(d_{\text{tip}}, L_{\text{arc}}) < 5\;\text{px}$ (`YOLOv11-22-1`, `YOLOv11-45-2`, `YOLOv11-110-2`)
   - `1` overlapping an already retained interval on the same OM (`YOLOv11-44-1`)
4. **Retained set:** **13** short intervals across **9** OM annotations (`5` YOLO26, `8` YOLOv11; [results/14_gap_measurements.csv](results/14_gap_measurements.csv)). Five of the 13 carry an `offset_flag` indicating at least one predicted tip lies $> 5\;\text{px}$ from $\gamma$.

### 3. Cross-Model Corridor Bridging

To test whether a YOLO gap is corroborated or bridged by other architectures (SAM3, U-Net, Detectron2), Lifafa extracts the 1-px predicted rim (morphology minus $3 \times 3$ erosion) of each comparator model's matched GT-associated components inside the corridor $d \le r$ and $u \in [-4, L_{\text{arc}} + 4]\;\text{px}$ along $\gamma$. A model **bridges** the gap (`*_path_* = 1`) if and only if a single 8-connected rim component touches both flanks ($u \le -1$ and $u \ge L_{\text{arc}} + 1$).

### 4. Whole-Outline Missing Membrane Percentage

To measure severity across all $5 \times 57 = 285$ model–OM pairs without tile-border bias, Lifafa clips $\gamma$ to the interior frame $[5, 1019]^2$ via Liang–Barsky clipping (dropping collinear border edges) to obtain the visible reference perimeter $L_{\text{obs}}$, and computes the exact analytic union of line–disk intersections between visible $\gamma$ segments and disks of radius $r \in \{8, 12, 16\}\;\text{px}$ centered on predicted interior rim pixels:

$$\text{Missing Membrane (\%)} = \frac{L_{\text{obs}} - L_{\text{covered}}(r)}{L_{\text{obs}}} \times 100$$

Unmatched predictions or predictions with zero GT-associated components contribute $100\%$ missing. Every analytic value is independently cross-checked against dense $0.125\;\text{px}$ midpoint quadrature (`dense_check`).

### 5. Frame-Relative & Pole-Relative Gap Localization

- **Frame position (`observable_arc_pos` $\in [0, 1)$):** Clockwise arc fraction of the gap midpoint along the visible outline starting from the topmost visible vertex (breaking ties to the left). Defined for all **13** intervals.
- **Pole position (`pole_arc_fraction` $\in [0, 0.5]$):** Exact arclength-weighted PCA principal axis of $\gamma$ intersected with the closed outline; normalized distance from the gap midpoint to the nearer principal-axis pole along the same side ($0$ at the pole, $0.5$ halfway along the lateral side). Computed **only** for unclipped, elongated outlines with axis ratio $\ge 1.25$ and exactly two principal-axis crossings (`7` of `13` intervals); explicitly withheld for `5` clipped outlines (`clipped_unknown`) and `1` nearly round outline (`round_ambiguous`, `YOLOv11-106-1`, axis ratio `1.092`).

---

## Findings on the 1024-px TileBac Test Set

### 1. Continuity Stratified by Growth Medium

Across the 57 annotated OMs at 1024 px (`47` R2A, `10` MOPS-glucose), YOLO continuity drops sharply on the small MOPS-glucose subset while SAM3 remains 100% continuous ([results/14_continuity_by_medium.csv](results/14_continuity_by_medium.csv)):

| Model | R2A Continuous (n = 47) | MOPS-glucose Continuous (n = 10) |
|---|---:|---:|
| YOLO26 | 43 / 47 (91.49%) | 3 / 10 (30.00%) |
| YOLOv11 | 39 / 47 (82.98%) | 1 / 10 (10.00%) |
| U-Net | 47 / 47 (100.00%) | 8 / 10 (80.00%) |
| Detectron2 | 43 / 47 (91.49%) | 6 / 10 (60.00%) |
| SAM3 | 46 / 47 (97.87%) | 10 / 10 (100.00%) |

<br>

![Outer membrane prediction continuity by medium](results/figures/fig1_continuity_by_medium.png)

*Figure 1 (`results/figures/fig1_continuity_by_medium.png`): Model-level OM prediction continuity stratified by R2A (`n = 47`) vs. MOPS-glucose (`n = 10`). Because the MOPS-glucose subset is small and imbalanced, these rates describe model behavior on this split and cannot establish a causal biological effect of growth medium.*

<br>

### 2. Selected Gap Measurements, Cross-Model Bridging & Locations

- **Gap sizes (`n = 13` intervals across `9` OMs):** Median predicted tip separation was **16.28 px (69.3 nm)**; median reference chord and reference arc were both **16.20 px (68.9 nm)** (range: `29.5 nm` to `212.1 nm` arc).
- **Cross-model bridging:** **SAM3 bridged 12 of 13** selected YOLO intervals at both 8 px and 12 px, and **13 of 13** at 16 px. **U-Net** and **Detectron2** each bridged **6 of 13** at 12 px.
- **Single 12-px SAM3 exception (`YOLOv11-75-1`, 212.1 nm arc):** Sensitive to support radius (bridged at 16 px, bridged by U-Net and Detectron2 at 12 px), and **14 pixels from another overlapping YOLO mask** enter the interval—highlighting that model-level fragmentation can be a mask-splitting artifact rather than missing membrane signal.
- **Locations:** All 13 intervals have frame-relative coordinates. Among the 7 eligible unclipped elongated outlines, **3** fall in the projected outer fifths (`end`) and **4** in the `middle`; pole coordinates are withheld on **5** clipped outlines and **1** near-round outline. Use the current `zone` column (`zone_v21` is retained for backwards comparison).

<br>

![Where the 13 selected prediction gaps fall](results/figures/fig3_gap_table_summary.png)

*Figure 3 (`results/figures/fig3_gap_table_summary.png`): Full per-interval summary of tip distance, reference chord, reference arc (nm), whole-outline missing OM %, frame position, pole position, and zone across the 13 retained intervals.*

<br>

### 3. Whole-Outline Uncovered Membrane Percentage

Across all 57 test-set OM outlines ([results/14_severity_summary.csv](results/14_severity_summary.csv)):

| Model | Mean Missing @ 8 px | Mean Missing @ 12 px | Mean Missing @ 16 px | R2A Mean @ 12 px (n=47) | MOPS-glu Mean @ 12 px (n=10) | Unmatched / No-Assoc (100% miss) |
|---|---:|---:|---:|---:|---:|---:|
| SAM3 | 7.78% | **5.92%** | 5.10% | 4.99% | 10.33% | 0 / 1 |
| YOLO26 | 10.43% | **9.28%** | 8.31% | 4.93% | 29.71% | 0 / 1 |
| YOLOv11 | 11.65% | **10.40%** | 9.37% | 4.02% | 40.37% | 2 / 0 |
| U-Net | 17.53% | **14.16%** | 12.52% | 6.35% | 50.90% | 1 / 1 |
| Detectron2 | 28.43% | **24.13%** | 22.79% | 14.35% | 70.09% | 2 / 6 |

<br>

![How much of the outer membrane did each model miss?](results/figures/fig4_missing_percentage.png)

*Figure 4 (`results/figures/fig4_missing_percentage.png`): Mean uncovered share of the visible GT outer-membrane perimeter at a 12-px tolerance across all 57 outlines, stratified by medium.*

<br>

---

## Limitations, Scope & Honest Interpretation

> [!WARNING]
> The submission video focuses on the measurement workflow and interactive tool without detailing these methodological constraints. Please read this section alongside the video and figures.

1. **Prediction gaps do not prove biological membrane damage:** Reproducing a gap length or missing-percentage score checks geometric accuracy on predicted masks. Because SAM3 bridges 12/13 selected YOLO gaps at 12 px (and 13/13 at 16 px), most YOLO interruptions in this test cohort reflect **architecture-specific prediction fragmentation**, not confirmed physical envelope ruptures.
2. **No independent real-image biological validation or external test cohort:** All real-image results come from the single pinned TileBac 1024-px test split (57 OMs across 52 tiles). Lifafa has **not** been validated against independent expert ground-truth labels of confirmed physical breaks, nor tested on newly acquired unseen cryo-EM specimens.
3. **Exploratory selection on inspected data & correlated observations:** Screening thresholds (radius stability, 12-px border margin, 5-px minimum length, 50-px upper arc limit, overlap deduplication) were refined while inspecting the benchmark cohort, and the 13 selected intervals lie on only 9 OM annotations (repeated intervals on one OM are non-independent observations). All real-tile summaries are therefore **descriptive**, not inferential.
4. **Localization offset & coverage-tolerance trade-offs:** Five of the 13 selected intervals have a predicted tip displaced $> 5\;\text{px}$ from the GT outline (`offset_flag = True`). Whole-outline uncovered percentage conflates genuine missing segments with spatial localization error, while larger tolerances (e.g. 12–16 px) can mask short interruptions.
5. **Small, imbalanced growth-medium comparison:** Only 10 OM annotations come from MOPS-glucose vs. 47 from R2A. Differences between media describe model behavior on this split only and cannot establish a causal effect of growth medium.
6. **Object score is not gap confidence:** The YOLO confidence score displayed in the Gap Review viewer is the object-level detection score; it does not quantify calibrated uncertainty or confidence in an individual gap.
7. **Automated 4-way discontinuity classification remains open work:** Separating *candidate biological break*, *model miss*, *uncertain/low-contrast region*, and *tile-edge/truncation artifact* using raw cryo-EM contrast/SNR features and blinded expert review is the next step beyond Lifafa v2.2.

---

## Validation, Reproducibility & Verification Status

We explicitly distinguish what can be **rerun directly from files bundled in this repository** from what requires the **external TileBac prediction archive**.

### 1. Self-Contained Bundled Verification (No External Archive Required)

Use 64-bit Python 3.11 in a fresh virtual environment from the repository root (Windows PowerShell):

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python code/15_gap_validation.py
```

**Documented expected output & verification scope:**

- **Pytest regression & table-integrity suite (`code/15_gap_validation.py`):** **28 tests pass** (exit code `0`), covering exact straight/corner/wraparound geometry, closed-ring non-bridging, border & weak-flank screening, 8-connectivity and island filtering, reversal invariance, sensitivity stability, analytic circle & ellipse coverage formulas, Liang–Barsky border clipping, pole/equator/rotation invariance, portable CSV comparator tests, and internal consistency assertions on the bundled `results/14_*.csv` release tables.
- **Synthetic circular phantom controls (`phantom()` vs. [results/15_gap_validation_phantoms.csv](results/15_gap_validation_phantoms.csv)):** Recovers **72 of 72** targeted circular openings across radii `{40, 80, 120}` px, arc lengths `{6, 12, 24, 40}` px, and 6 orientations, with mean absolute error (MAE) of **0.506 px** for straight tip distance and **0.441 px** for reference arc length (exact match to the released CSV).
- **Analytic vs. numerical coverage cross-check ([results/14_perimeter.csv](results/14_perimeter.csv)):** Maximum disagreement between exact analytic line–disk coverage and dense $0.125\;\text{px}$ numerical quadrature is **0.081 percentage points** (`0.080530` pp) across **855** comparisons (285 model–OM pairs $\times$ 3 radii).

> [!NOTE]
> **What the bundled check does NOT verify:** Running `code/15_gap_validation.py` standalone verifies the geometric measurement engine on idealized synthetic rings and internal consistency of the released CSVs. It does **not** regenerate the 13 real-tile YOLO gap measurements or 285 perimeter rows from raw model predictions, and does **not** prove biological break detection on real cryo-EM micrographs.

### 2. Full Real-Image Replay (Requires External Archive)

Full end-to-end regeneration from saved model predictions requires the TileBac team's original `TileBac_Hackathon_Package.tar.gz` archive (excluded from this repository along with model weights).

**Exact input availability in this repository (59 SHA-256 pinned files in `code/14_gap_length.py`):**

- **Bundled (53 of 59):** All 52 1024-px test tile JPEGs (`data/1024p-COCO-test/*.jpg`) plus `results/11_boundary_continuity_per_instance.csv` (matching the pinned SHA-256 with LF line endings).
- **Missing / External archive required (6 of 59 for scripts 14–16):**
  - `YOLO26_1024_test.json`
  - `YOLOv11_1024_test.json`
  - `Detectron2_1024_test.json`
  - `SAM3_1024_test.json`
  - `U-Net_1024_test.json`
  - `gt_1024.json` (`unified_evaluation/work/gt_1024.json`; note `data/1024p-COCO-test/_annotations.coco.json` is bundled for reference but does not share the pinned normalized archive SHA-256)
- **Additional external files required only for baseline script 11 (`prepare_baseline.py`):** `work/gt_640.json` and the five `*_640_test.json` prediction files.

To perform a full replay into a fresh directory outside the checkout:

```powershell
# Lifafa v2.2 gap measurement, full replay audit, and HTML/figure rebuild
& $python code/14_gap_length.py ../replay --archive "$HOME\Downloads\TileBac_Hackathon_Package.tar.gz"
& $python code/15_gap_validation.py ../replay
& $python code/16_gap_viewer.py ../replay
```

If the 59 verified files are already staged in `../replay/data`, omit `--archive` and its path. Script 14 performs no network requests, training, or GPU inference; it verifies every input SHA-256 and regenerates all measurements and crop overlays. Script 15 runs the 28 unit tests, audits GEOS geometry, source mask membership, clipping, and pole/frame locations, and verifies all **7** published CSVs against the release (exact match on headers, IDs, labels, and counts; floating-point tolerance `rel_tol=1e-11`, `abs_tol=1e-10`). Script 16 rebuilds `interactive/Lifafa-Gap-Review.html` and `results/figures/fig1`–`fig4`.

To independently verify the unchanged TileBac baseline scripts (`11`–`13`):

```powershell
& $python prepare_baseline.py "$HOME\Downloads\TileBac_Hackathon_Package.tar.gz"
& $python code/11_boundary_continuity.py
& $python verify_baseline.py
```

Use normal Python with assertions enabled (do not pass `-O`).

---

## Published Tables & Repository Contents

### Published CSV Tables (`results/`)

| File | Unit of Observation |
|---|---|
| [results/11_boundary_continuity.csv](results/11_boundary_continuity.csv) | Baseline model-level continuity summary across 5 models $\times$ 2 resolutions $\times$ 2 classes |
| [results/11_boundary_continuity_per_instance.csv](results/11_boundary_continuity_per_instance.csv) | Baseline per-GT-instance continuity audit table |
| [results/14_gap_measurements.csv](results/14_gap_measurements.csv) | **13** selected YOLO OM intervals with coordinates, lengths (px/nm), cross-model bridging, and locations |
| [results/14_gap_review_all20.csv](results/14_gap_review_all20.csv) | All **20** short candidates passing the first screen, including exact exclusion reasons |
| [results/14_long_intervals.csv](results/14_long_intervals.csv) | **18** candidates excluded solely for exceeding the 50-px upper arc limit |
| [results/14_perimeter.csv](results/14_perimeter.csv) | All **285** model–reference OM pairs (5 models $\times$ 57 OMs) with analytic & dense-check missing % |
| [results/14_severity_summary.csv](results/14_severity_summary.csv) | Model means, medians, matched-only means, and perimeter-weighted pooled estimates at 8, 12, and 16 px |
| [results/14_continuity_by_medium.csv](results/14_continuity_by_medium.csv) | 1024-px OM continuity stratified by R2A (`n = 47`) and MOPS-glucose (`n = 10`) |
| [results/15_gap_validation_phantoms.csv](results/15_gap_validation_phantoms.csv) | **72** circular synthetic control targets with known ground-truth chord and arc lengths |

### Code & Data Layout

```text
Lifafa/
├── code/
│   ├── 11_boundary_continuity.py   # TileBac baseline continuity analysis (unchanged)
│   ├── 12_continuity_figure.py     # Baseline continuity visualization (unchanged)
│   ├── 13_continuity_gallery.py    # Baseline visual audit gallery (unchanged)
│   ├── 14_gap_length.py            # Lifafa v2.2 cyclic gap length, bridging, coverage & localization
│   ├── 15_gap_validation.py        # 28 regression tests, 72 phantom controls & full replay auditor
│   └── 16_gap_viewer.py            # Offline Gap Review HTML & publication figure generator
├── data/
│   ├── 1024p-COCO-test/            # 52 test tiles (1024 px) + reference COCO annotations
│   └── 640p-COCO-test/             # 52 test tiles (640 px) + reference COCO annotations
├── interactive/
│   ├── Lifafa-Gap-Review.html      # Offline interactive gap & missing-percentage reviewer
│   └── Lifafa-Envelope-Showcase.html # Standalone v1.9 native-tile envelope showcase
├── results/
│   ├── figures/                    # fig1–fig4 PNG figures (300 DPI)
│   ├── 12_YOLOv11_continuity_example.png
│   └── *.csv                       # Baseline (11_*) and Lifafa v2.2 (14_*, 15_*) tables
├── config.py                       # Baseline working-directory configuration
├── prepare_baseline.py             # Safe archive stager for baseline scripts 11–13
├── verify_baseline.py              # Exact row-for-row baseline CSV verifier
└── requirements.txt                # Pinned Python 3.11 dependencies
```

---

## Related Repositories & Credits

- **TileBac Membrane Continuity Hackathon (upstream benchmark):** [Sireesiru/TileBac-Membrane-Continuity-Hackathon](https://github.com/Sireesiru/TileBac-Membrane-Continuity-Hackathon)
- **Main TileBac dataset & unified segmentation evaluation:** [Sireesiru/TileBac-ultralow-dose-montage-tiles](https://github.com/Sireesiru/TileBac-ultralow-dose-montage-tiles)
- **Dataset:** [TileBac ULDM Benchmark Dataset](https://huggingface.co/datasets/LynnMass/tilebac-ULDM-benchmark-dataset) by LynnMass, BCET Montage ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The gap study uses the 1024-px COCO export v8; the envelope showcase uses an earlier separate native-tile study. Figures include crops, enlargements, and overlays.
- **Study reference:** [TileBac Study (DOI: 10.64898/2026.06.08.731030)](https://doi.org/10.64898/2026.06.08.731030)
- **Contributions & tooling:** TileBac images, reference annotations, saved model predictions, and the continuity baseline (`scripts 11–13`) were supplied by the TileBac team. The Lifafa v2.2 extension adds cyclic contour gap measurements, exact coverage, frame/pole localization, cross-model bridging, synthetic validation, and interactive review. OpenAI Codex assisted with implementation and testing; Google Gemini assisted with code review and documentation. Third-party software retains its own licenses.
