# Prepared tutorial data

Download the prepared inputs, frozen predictions and example checkpoints from
**[Figshare](https://doi.org/10.6084/m9.figshare.35214241)**. These tutorials use [data version 1](https://doi.org/10.6084/m9.figshare.35214241.v1).
The ten data files total **286.37 MB**; the additional README and manifests are
small attachments. All downloads are public and require no API token.

## Choose the packs for your workflow

| Tutorial | Required prepared packs | Optional |
|---|---|---|
| 1 — training and benchmark | 01, 02, 08 | 03 for checkpoint replay |
| 2 — inputs and target queries | 01, 02, 03, 08 | Selected arm training |
| 3 — spatial maps | 01, 02, 03, 08 | — |
| 4 — unmeasured targets | 01, 04, 05, 06, 08 | 07: ACB-I API |
| 5 — pretrained source example | 03, 09 | Own model + inputs |
| 6 — compact supervised example | 09 | Own inputs + split JSON |

## Download files

Sizes use decimal MB (1 MB = 1,000,000 bytes). Exact byte counts, public file IDs
and SHA-256/MD5 checksums are in [the download manifest](release/figshare_downloads.csv).

| Download | MB | Contents |
|---|---:|---|
| [01_common.zip](https://ndownloader.figshare.com/files/72204883) | 11.460 | RNA, coordinates, labels, metadata, splits and scalers |
| [02_benchmark_predictions.zip](https://ndownloader.figshare.com/files/72204886) | 40.360 | Five-fold predictions for three seeds |
| [03_ablation_and_models.zip](https://ndownloader.figshare.com/files/72204889) | 61.458 | Input/query ablations and eight selected checkpoints |
| [04_target_scores_and_models.zip](https://ndownloader.figshare.com/files/72204895) | 36.476 | Withheld/unmeasured-target scores and eight selected checkpoints |
| [05_target_inputs.zip](https://ndownloader.figshare.com/files/72204898) | 13.568 | Reference/spatial features and auxiliary inputs |
| [06_external_evidence.zip](https://ndownloader.figshare.com/files/72204901) | 0.017 | Reconstruction, morphology and Allen evidence tables |
| [07_acb_confirmation.zip](https://ndownloader.figshare.com/files/72204904) | 4.709 | Optional ACB-I confirmation predictions |
| [08_manuscript_figure_data.zip](https://ndownloader.figshare.com/files/72204907) | 63.278 | Plot tables, atlas meshes and verified image layers |
| [09_user_data_examples.zip](https://ndownloader.figshare.com/files/72204910) | 0.612 | Source replay and compact supervised examples |
| [sp.PFC.h5ad](https://ndownloader.figshare.com/files/72204940) | 54.431 | Full processed PFC input for main-repository notebook 01 |

Tutorials 5–6 load their portable folders independently of pack 01. Tutorial 6
generates weights in `outputs/`; these are not duplicated in pack 09.
The `Full_fold0_seed42.pt` checkpoint for Tutorial 5 is in pack 03; its matching
input contract and example cells are in pack 09. Packs 03 and 04 contain 16
selected checkpoints in total.

## Extract the selected archives

Extract ZIPs at the repository root, keeping their existing `data/` prefix:

```text
CoProjNet_Tutorials/
  data/
    common/          # pack 01
    predictions/     # pack 02
    models/          # pack 03
    manuscript_figures/  # pack 08
    user_examples/   # pack 09
  notebooks/
```

For a custom data location, set `COPROJNET_TUTORIAL_DATA` to the directory
containing `common/`, `models/` and the other extracted folders.
Keep regenerated results in `outputs/`.

The six online tutorials use the prepared packs and do not additionally require
`sp.PFC.h5ad`. The companion model repository's notebook
`01_CoProjNet_from_spPFC.ipynb` reads that H5AD directly: place it in
`data/sp.PFC.h5ad`, or set `COPROJNET_SP_PFC_H5AD` to its path.
Main-repository notebooks 02/03 correspond to online Tutorials 5/6 and use
`COPROJNET_DATA_DIR` for a custom data directory.

## Verify the selected inputs

Check each downloaded archive against `release/figshare_downloads.csv` before
extracting it. For example, with the archives downloaded into `downloads/`:

```python
from pathlib import Path
import pandas as pd
from coprojnet_tutorials.core import file_sha256

required = {'03_ablation_and_models.zip', '09_user_data_examples.zip'}  # Tutorial 5
downloads = pd.read_csv('release/figshare_downloads.csv')
for row in downloads.loc[downloads.filename.isin(required)].itertuples():
    path = Path('downloads') / row.filename
    assert path.stat().st_size == row.bytes
    assert file_sha256(path) == row.sha256
```

After extraction, verify the corresponding assets:

```python
members = pd.read_csv('release/pack_membership.csv')
for row in members.loc[members.archive.isin(required)].itertuples():
    path = Path('data') / row.file
    assert path.stat().st_size == row.bytes
    assert file_sha256(path) == row.sha256
```

The member manifest lists 199 data/analysis assets; the nine ZIPs contain 203
file members when their four embedded metadata wrappers are included.
Archive-level checksums are also in `release/archive_manifest.csv`.
Public provenance uses portable `source://` identifiers. These identify historical
sources and runs; they are not local paths or download URLs.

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

## Cite the data

He, Y. (2026). *CoProjNet: tutorial datasets, frozen predictions and example model
checkpoints* (Version 1). Figshare. [10.6084/m9.figshare.35214241.v1](https://doi.org/10.6084/m9.figshare.35214241.v1).
[Download BibTeX](release/data_citation.bib).

The Figshare record is published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Preserve the source citations and provenance supplied with reused SPIDER-seq,
MERFISH, reconstruction and Allen-derived assets. Code remains under the MIT
license; cite the software separately using `CITATION.cff`.
