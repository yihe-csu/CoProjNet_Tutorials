# Execution modes and outputs

Each figure group has its own code cell. The notebooks save results under
`outputs/`, independently of their input packs.

| Tutorial | Default execution | Optional control |
|---|---|---|
| 1 | Train one fold; summarize OOF | `RUN_TRAINING=False` |
| 2 | Compare saved input/query models | `RUN_OPTIONAL_TRAINING` |
| 3 | Frozen spatial/local plots | — |
| 4 | Replay, consensus and anatomy | `RUN_OPTIONAL_TRAINING` |
| 5 | Compatibility and scoring | Model/input/target paths |
| 6 | Fit, reload and evaluate | Input folder + split JSON |

Figure/table outputs use `outputs/tutorialN/`. Tutorial 1 training artifacts
use `tutorial1_training_cpu/`; a new fit can use a new `RUN_FOLDER`.
Optional fits use `optional_T2/` or `optional_T4/`; select the desired arm/task
in the notebook. Tutorial 6 keeps each fit in `tutorial6/<run_dir>/`.

Tutorial 1 uses up to 200 CoProjNet epochs and 500 SPIDER-seq boosting rounds,
with 20-round validation patience. A completed tutorial fit is reused only when
its configuration and checkpoint hashes match. Tutorial 6 uses the epoch and
patience settings in its JSON (60 and 10 for the compact example).

Figures export fixed-size 600dpi PNG, PDF and SVG, with editable text/vector
annotations and rasterized dense/image layers. Per-figure JSON records physical
size, hashes and alignment. Exact model/output fields appear beside the relevant
notebook cell; [plotting provenance](Manuscript_figures.md) defines the estimands.

Website builds display the saved outputs with `nbsphinx_execute='never'` and
start no training. See [Installation](../Installation.md) for devices/paths and
[User-data formats](User_data.md) for adapting inputs.
