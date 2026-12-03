# Plotting and source provenance

The four Tutorials use the authors' original drawing code, with portable input
bindings. Final assembled Figures 2–5 determine panel numbering, plot types and
colors. These pages select representative panels rather than reproducing every
manuscript analysis.

| Page | Original panels | What is redrawn |
|---|---|---|
| 1 | 2b, 2c, 2d, 2e, 2g | Five metric groups with fold points; paired target gains with seed points; gains across 36 sections; seed-42 micro PR curves; 5×3 fold–seed gain heatmap |
| 2 | 3a, 3d, 3e | Input-ablation fold points and mean/SD; signed target-query gains; section-query lollipop plot |
| 3 | 4a, 4b, 4d, 4e, 4f, 4i right, 4j | Anatomical sampling;3D maps;matched section;complete local comparison;local AUROC;three-target external spatial group;source-share scatter |
| 4 | 5b, 5d, 5f bars, 5g, 5h, 5i, 5j | Reference transfer; screening gains/locators; consensus bars; spatial candidates; regional allocation; two-neuron whole/local group; Allen tracer group |

Each Notebook calls its chapter module in
`coprojnet_tutorials/manuscript_figures/`. Drawing functions are readable Python;
the longer Figure 5 source blocks are separate files in its `_sources/` folder.
`release/manuscript_panel_manifest.csv` records source Notebook cells, public
drawing entry points, output names and scientific definitions. Source code
hashes and documented adaptations accompany it in `release/figure_provenance/`.

## Changes limited to presentation and portability

Original numerical inputs, ordering, scientific transforms, seeds, candidate
identities and coordinate geometry are retained. Adaptations replace author-only
paths, bind explicit input fields, add fixed-frame exports, match final assembly
palettes/letters, and give existing text enough space. One query-gain annotation
is raised slightly to avoid seed markers. No new chart family replaces an
original panel.

Figure 5 numbering changed during assembly: the source consensus panel named
`g` is final **5f**; source spatial panel `f` is final **5g**; source regional
panel `g` is final **5h**. The final consensus colors are light blue/brown,
while spatial candidates use gold/teal. These are separate scientific encodings.

## Different estimands are kept separate

- Tutorial 1 trains fold 0 / seed 42, then evaluates the five-fold prediction
  set across three seeds. Fold summaries average seeds within folds; target
  summaries pool out-of-fold cells within each seed before averaging seeds.
  Section gains average the three seeds. The precision–recall curves use
  seed-42 pooled out-of-fold predictions. Each plot has its own execution cell.
- Fig. 3a shows five fold-level points and sample SD across folds. Fig. 3d retains
  all three seed effects and the two negative mean effects. Technical seeds and
  cross-validation folds are not independent animals.
- Fig. 4f uses the archived local-stratum AUROC and its eligibility policy,
  with all 15 targets and all three input arms. The current reader page focuses on the all-target local AUROC and the complete matched local comparison.
- Fig. 5d retains a 3,600-candidate budget per model/target and gains of +34/+40.
  ENTl-I strict consensus is cross-reference support, not measured accuracy.
  Its 44.3%/47.2% comparison is shown without claiming higher Joint stability.
  Regional relative allocation normalizes candidate share by screenable-cell
  share; it is not enrichment of experimentally verified projection cells.

## Default three-dimensional rendering

The atlas/cell scenes are rendered from genuine CCF2017 surface meshes and
actual cell coordinates during default execution. All 124,829 cells are retained in the 3D cell scenes. The prepared
native BLA/ACB mesh vertices/faces are rendered again with the original common
camera and hemisphere convention; the large annotation volume need not be
downloaded by a reader.

Numba, SciPy, Matplotlib and Pillow provide the original CPU pipeline. The seven
OBJ files are verified against the original SHA-256 fingerprints before use;
default rendering is offline. Three-dimensional images are rasterized outputs
inside SVG/PDF, while labels, axes and statistical marks retain editable vector
objects. These files are not claimed to be editable vector 3D meshes.

The Tutorial4 single-neuron group assembles four verified native Cycles layers
with newly drawn labels and scale bars. The Allen group uses official raw JPEGs,
the recorded0.25-alpha CCF locator and a separate CCF coronal reference. Its
crop, hemisphere, display ranges and scale calculations follow the original
source. These image layers remain raster data inside editable vector layouts.
Atlas locators describe anatomy; external evidence supports the source-region
projection relationship.

## Outputs and verification

Every panel produces fixed-physical-size PNG (600 dpi), SVG and PDF below the
page's `outputs/tutorialN/` directory and displays the newly exported image in
the Notebook. Per-figure JSON records size, hashes and measured alignment.
Original unequal widths/insets are explicitly described rather than distorting
tissue geometry to force an equal grid.

The delivered notebooks preserve successful complete execution outputs. The
author validation uses a fresh `st` kernel per page; documentation builds use
saved outputs and never launch training. See the delivery report for actual
execution, rendered font/collision checks and remaining release limitations.

## Tutorial 3 plot groups

Each of the seven groups has an independent plotting cell. The local comparison
combines atlas locators, the MOs/PL examples and all ten eligible strata. The
external spatial group contains six maps in one cell. The source-share scatter
uses the Full model's 75 region–target combinations (Pearson r=0.800801).
The external example reads the frozen17-gene/two-coordinate predictions and
the recorded exploratory section-specific alignment. Legacy optional contrast
assets remain archived; they are no longer part of the reader notebook.

## Tutorial 4 plot groups

Seven independent cells draw b,d,f-bars,g,h,i,j. The reader page omits the c
mechanism and the upper consensus schematic. Their previous exports remain
archived in the provenance manifest. The transfer group uses Reference-only
logistic predictions and20 frozen shuffles; the gain group compares Joint with
the matched neural model. The morphology group combines both neurons' whole
and local views in one figure; the Allen group combines the native images,
CCF locator/reference and region-level unionize values.
