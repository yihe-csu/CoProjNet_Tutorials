# Prepare your data for prediction or training

Tutorial 5 checks input compatibility and uses a trained checkpoint. Tutorial 6
fits a model from measured spatial projection labels. Both use the same portable
dataset format and prediction interface.

## A portable dataset folder

| File | Meaning |
|---|---|
| `expression.npz` | SciPy CSR cell-by-gene matrix; measured nonnegative values |
| `coordinates.npy` | Numeric cell-by-coordinate array, in the declared axis order |
| `cells.csv` | Unique `cell_id`, `section_id`, and optional animal/source-region metadata, in matrix row order |
| `features.csv` | One `gene_name` per expression column, in matrix column order |
| `dataset.json` | Gene/coordinate/target names and explicit measurement/frame/label definitions |
| `labels.csv` | Required for supervised training; `cell_id` plus fully observed binary target columns |
| `input_manifest.json` | Generated file checksums when using `save_user_dataset()` |

Labels are joined by unique cell IDs. The expression and coordinate arrays use
the row order of `cells.csv`. Missing gene measurements and unassayed projection
labels retain their missing status; this fully observed training route requires
them to be resolved before fitting.

## Import a measured h5ad layer

`anndata` is included in `requirements.txt` for `.h5ad` import. Explicitly select
the measured layer and the observation columns; the importer performs no gene
imputation, expression normalization or coordinate registration.

Copy the [dataset-definition template](../configs/user_dataset_definition.json)
and replace its descriptive fields with your actual assay and coordinate information.

```python
from coprojnet_tutorials.user_workflow import from_h5ad, save_user_dataset

definition = {
    'dataset_id': 'my_PFC_cohort',
    'expression': {
        'id': 'my_measured_expression_v1',
        'unit': 'state the measured quantity',
        'normalization': 'state the exact processing steps',
    },
    'coordinates': {
        'id': 'my_shared_native_frame_v1',
        'unit': 'um',
        'frame': 'describe axes, origin, orientation and section/animal alignment',
    },
    'label_definition': 'describe the measured projection assay and side convention',
}
data = from_h5ad(
    'my_data.h5ad', layer='counts',
    coordinate_columns=('native_x_um', 'native_y_um'),
    target_columns=('BLA_measured', 'ACB_measured'),
    section_key='section_id', animal_key='animal_id', region_key='region',
    definition=definition,
)
save_user_dataset(data, 'my_prepared_cohort')
```

Choose the actual measured layer; a layer name alone does not determine its
units or preprocessing. Importing materializes the selected expression matrix.
For large transcriptomes, choose a justified panel using training data and plan
the corresponding memory budget before fitting. The model derives its dimensions
from the resulting feature and target schema.

## Input contract types

| Contract kind | Compatible input |
|---|---|
| `user_supervised` (Tutorial 6) | Trained gene panel and declared expression/coordinate definitions |
| `original_source` (bundled 32-gene model) | Exact verified archived source representation (`verified_source_replay`) |
| Hidden/unmeasured-target task (Tutorial 4) | 32 binary RNA detection features (coordinates excluded from target head) |

## Pretrained prediction

Tutorial 5 loads a checkpoint and matching input contract, aligns measured genes
by name, checks expression/coordinate definitions and exports projection scores.
Extra genes are allowed; required genes must be measured. For the bundled
32-gene `original_source` checkpoint, audited reference tables provide
[gene definitions](../release/deployment/original_gene_reference.csv),
[coordinate provenance](../release/deployment/original_coordinate_reference.csv),
and [target definitions](../release/deployment/original_target_reference.csv);
new external assays require resolving upstream expression construction,
physical/CCF-to-model coordinate transform, and original I/C side encoding.

## Train with your cohort's projection labels

The supervised route needs expression, coordinates and measured projection
labels. A separate scRNA-seq reference is optional for later reference-supervised
extensions. Source-region annotations are metadata; `num_targets` counts the
measured projection output columns.

Create nonoverlapping training, validation and test groups. Section-held-out
splits answer section generalization; animal-held-out splits need distinct
training, validation and test animals. All preprocessing and graph construction
use training cells only; validation selects the checkpoint, followed by test
evaluation. Positive and negative training/validation examples are required for
each target.

Start with the [group-split configuration](../configs/user_training_split.json),
replace its group IDs, and set `COPROJNET_USER_TRAIN_CONFIG` to that file in
Tutorial 6. IDs are preserved as strings, including leading zeros. Missing or
blank animal/section keys are rejected before splitting.

Native coordinates can be used when their meaning is coherent across the
samples being compared. Record the units, orientation, origin and anatomical
correspondence. Independent image origins or min-max scaling are not registration.
The saved user model contains its own feature schema, declared input definitions,
scalers, graph and configuration. Definition-compatible inference is a technical
input check; assess biological generalization in the intended cohort.

The compact 17-gene/2D/3-target example is sampled from real SPIDER-seq records,
using only input IDs to choose cells. It is a training tutorial, separate from
the historical 17-gene transfer study and the full manuscript benchmark.
