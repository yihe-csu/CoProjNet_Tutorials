# CoProjNet Tutorials

<p align="center">
  <img src="./docs/source/_static/figures/CoProjNet_overview.png" alt="CoProjNet framework overview" width="90%">
</p>

**CoProjNet** integrates gene expression, anatomical coordinates and co-projection
relationships to predict neuronal projection profiles, map spatial patterns and
prioritize candidates for spatially unmeasured targets.

Six executable notebooks include saved results and figures for direct reading.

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

[Installation](Installation.md) covers environments, CPU/CUDA and optional `.h5ad`
support. [User-data formats](docs/User_data.md) explains how to prepare your
cohort; [model input contracts](docs/Input_contract.md) defines compatibility.
Public data download links will be added when the prepared packs are released.

## Documentation and references

The website uses the standard Read the Docs theme. Build instructions are in
[docs/README.md](docs/README.md); edit canonical files in `notebooks/` and the
reusable Python modules in `coprojnet_tutorials/`.

- [Execution modes](docs/Execution_modes.md): training switches and output locations
- [Plotting provenance](docs/Manuscript_figures.md): drawing implementations and statistical definitions
- [Data and code provenance](release/Provenance.md): portable source and checksum records

The bundled `vendor/CoProjNet/` snapshot supplies the model APIs. An alternative
compatible checkout can be selected with `COPROJNET_CODE_ROOT`.

Code is distributed under the [MIT license](LICENSE). See [CITATION.cff](CITATION.cff)
for software attribution; manuscript citation and public repository/site links
will accompany publication. Third-party data retain their source licenses.
