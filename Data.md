# Prepared tutorial data

The prepared packs are validated on the author's server. Public Figshare
download links and DOI are pending release. Extract selected archives at the
repository root; their members populate `data/`.

## Choose the packs for your workflow

| Tutorial | Required prepared packs | Optional |
|---|---|---|
| 1 — training and benchmark | 01, 02, 08 | 03 for score-only mode |
| 2 — inputs and target queries | 01, 02, 03, 08 | Selected arm training |
| 3 — spatial maps | 01, 02, 03, 08 | — |
| 4 — unmeasured targets | 01, 04, 05, 06, 08 | 07: ACB-I API |
| 5 — pretrained source example | 03, 09 | Own model + inputs |
| 6 — compact supervised example | 09 | Own inputs + split JSON |

| Archive | Contents |
|---|---|
| `01_common.zip` | RNA, coordinates, labels, metadata and splits |
| `02_benchmark_predictions.zip` | Five-fold predictions for three seeds |
| `03_ablation_and_models.zip` | Input/query ablations and checkpoints |
| `04_target_scores_and_models.zip` | Withheld/unmeasured-target scores and models |
| `05_target_inputs.zip` | Reference/spatial features and auxiliary inputs |
| `06_external_evidence.zip` | Reconstruction, morphology and Allen evidence |
| `07_acb_confirmation.zip` | Additional ACB-I confirmation predictions |
| `08_manuscript_figure_data.zip` | Plot tables, atlas meshes and verified image layers |
| `09_user_data_examples.zip` | Source replay and compact supervised examples |

Tutorials 5–6 load their portable folders independently of pack 01. Tutorial 6
generates weights in `outputs/`; these are not duplicated in pack 09. The
optional pack-07 API is `coprojnet_tutorials.confirmation.acb_confirmation(pfc)`.

## Verify the selected inputs

`release/pack_membership.csv` is the complete file inventory. It distinguishes
inputs, predictions, models, evaluation labels and QA references. Archive
checksums are in `release/archive_manifest.csv`.

```python
from pathlib import Path
import pandas as pd
from coprojnet_tutorials._shared import file_sha256

required = {'01_common.zip', '02_benchmark_predictions.zip',
            '08_manuscript_figure_data.zip'}  # Tutorial 1
members = pd.read_csv('release/pack_membership.csv')
for row in members.loc[members.archive.isin(required)].itertuples():
    path = Path('data') / row.file
    assert path.stat().st_size == row.bytes
    assert file_sha256(path) == row.sha256
```

Keep inputs separate from regenerated `outputs/`. Public manifests use portable
source identifiers; original author path mappings are retained locally.

## Anatomical and external examples

Pack 08 contains compact verified meshes, so atlas views render offline from
real geometry and actual cell coordinates. The all-PFC 3D scenes retain all
124,829 cells. Complete annotation volumes, SWCs and Blender scenes are outside
these compact packs.

The MERFISH examples use archived 17-gene/two-coordinate predictions and their
recorded section-specific alignment. Morphology groups assemble verified native
Cycles layers; Allen groups use official fluorescence JPEGs and the recorded
crop, scale, side and display metadata. Source-specific evidence accompanies
these assets. See [plotting provenance](docs/Manuscript_figures.md).

Third-party SPIDER-seq, reconstruction and Allen-derived assets retain their
original licensing and attribution requirements. Redistribution review remains
part of the pending data release; the code license does not relicense these data.
