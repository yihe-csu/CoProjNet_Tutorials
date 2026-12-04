# CoProjNet Tutorials

[![Documentation Status](https://readthedocs.org/projects/coprojnet-tutorials/badge/?version=latest)](https://coprojnet-tutorials.readthedocs.io/en/latest/)

<p align="center">
  <img src="./docs/source/_static/figures/CoProjNet_overview.png" alt="CoProjNet framework overview" width="90%">
</p>

**CoProjNet** integrates gene expression, anatomical coordinates and co-projection
relationships to predict neuronal projection profiles, map spatial patterns and
prioritize candidates for spatially unmeasured targets.

Read the rendered tutorials online at
**[coprojnet-tutorials.readthedocs.io](https://coprojnet-tutorials.readthedocs.io/en/latest/)**.
All six executable notebooks also include saved results and figures for direct
reading.

## Worked examples

| Tutorial | What you will do |
|---|---|
| [1. Training and benchmark](notebooks/01_Training_and_Benchmark.ipynb) | Train CoProjNet and the SPIDER-seq baseline; examine overall, target-wise and section-wise prediction performance |
| [2. Inputs and target queries](notebooks/02_Inputs_and_Target_Queries.ipynb) | Compare molecular, spatial and cell-conditioned target-query contributions |
| [3. Spatial maps and local evaluation](notebooks/03_Spatial_Maps_and_Local_Evaluation.ipynb) | Explore anatomical maps, local prediction and cross-platform regional patterns |
| [4. Unmeasured target expansion](notebooks/04_Unmeasured_Target_Expansion.ipynb) | Prioritize ENTl-I candidates and examine independent reconstruction and tracing evidence |

## Using your own data

| Tutorial | What you will do |
|---|---|
| [5. Predict on your PFC data](notebooks/05_Predict_on_Your_PFC_Data.ipynb) | Check input compatibility, load a model and export projection scores and candidate shortlists |
| [6. Train on your labeled data](notebooks/06_Train_on_Your_Labeled_Data.ipynb) | Fit a model for your gene panel, coordinate frame and measured targets; export it for Tutorial 5 |

Start with Tutorials 1–4 to explore the worked examples. Use Tutorial 5 with a
compatible checkpoint, or Tutorial 6 when fitting to your own measured labels.

## Quick start

Use **Python 3.12**, the validated scientific environment. Install the runtime,
prepare the [data packs](Data.md), then open the notebooks:

```bash
python -m pip install -r requirements.txt
jupyter lab notebooks/
```

[Installation](Installation.md) covers environments, CPU/CUDA, `.h5ad` support,
and execution modes. [User-data formats and input contracts](docs/User_data.md)
explains how to prepare your cohort and check compatibility with pretrained or
custom models. Prepared data and checkpoints are available on
[Figshare](https://doi.org/10.6084/m9.figshare.35214241); the [data guide](Data.md) provides direct downloads,
workflow-specific pack selection and checksum verification.

## Documentation and references

The online documentation is published at
[coprojnet-tutorials.readthedocs.io](https://coprojnet-tutorials.readthedocs.io/en/latest/).
To build the Read the Docs site locally, install `requirements-docs.txt` and run
`python tools/build_docs.py`; edit canonical files in `notebooks/` and reusable
Python modules in `coprojnet_tutorials/`.

- [Online documentation](https://coprojnet-tutorials.readthedocs.io/en/latest/): rendered tutorials, guides, and downloadable notebooks
- [Installation and execution modes](Installation.md): environments, training switches, and output locations
- [Data packs](Data.md): pack structure, download layout, and verification
- [User-data formats and input contracts](docs/User_data.md): preparing custom cohorts and model compatibility
- [Manuscript figure mapping](docs/Manuscript_figures.md): plotting implementations and statistical definitions

The bundled `vendor/CoProjNet/` snapshot supplies the model APIs. An alternative
compatible checkout can be selected with `COPROJNET_CODE_ROOT`.

Code is distributed under the [MIT license](LICENSE). See [CITATION.cff](CITATION.cff)
for software attribution; manuscript citation will accompany publication.
Tutorial data: He, Y. (2026), [Figshare version 1](https://doi.org/10.6084/m9.figshare.35214241.v1)
([BibTeX](release/data_citation.bib)). The data record uses CC BY 4.0; preserve
the accompanying source attributions for reused assets.
