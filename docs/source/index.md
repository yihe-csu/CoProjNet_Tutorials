# CoProjNet Tutorials

Train a measured-target model, examine its components, interpret real spatial
maps, and prioritize candidates for an unmeasured target. Four worked examples
are followed by two guides for predicting and training with your own data.
The pages preserve executed outputs; website builds display the saved results.
Source notebooks and reusable code are hosted on
[GitHub](https://github.com/yihe-csu/CoProjNet_Tutorials).
Prepared datasets and checkpoints are available on [Figshare](https://doi.org/10.6084/m9.figshare.35214241);
the {doc}`data guide <_generated/Data>` lists downloads and required packs.

```{figure} _static/figures/CoProjNet_overview.png
:alt: CoProjNet framework integrating gene expression, anatomical coordinates and co-projection relationships for neuronal projection prediction.
:width: 100%
:align: center
:target: _static/figures/CoProjNet_overview.png

CoProjNet combines molecular and spatial features with co-projection relationships to predict neuronal projection profiles, map spatial projections and prioritize candidate neurons. Click the overview to enlarge.
```

## Choose your starting point

| Goal | Recommended route |
|---|---|
| **Understand CoProjNet & paper analyses** | Follow the four worked examples in order: {doc}`Tutorial 1 <_generated/01_Training_and_Benchmark>` → {doc}`Tutorial 4 <_generated/04_Unmeasured_Target_Expansion>` |
| **Score a compatible cohort or inspect the pretrained contract** | Start with {doc}`Tutorial 5 <_generated/05_Predict_on_Your_PFC_Data>` |
| **Train on your own gene panel, coordinate frame, and projection labels** | Start with {doc}`Tutorial 6 <_generated/06_Train_on_Your_Labeled_Data>`, then plug your exported checkpoint and contract into {doc}`Tutorial 5 <_generated/05_Predict_on_Your_PFC_Data>` |

```{toctree}
:maxdepth: 1
:caption: Getting started

_generated/Installation
_generated/Data
```

```{toctree}
:maxdepth: 1
:caption: Worked examples

_generated/01_Training_and_Benchmark
_generated/02_Inputs_and_Target_Queries
_generated/03_Spatial_Maps_and_Local_Evaluation
_generated/04_Unmeasured_Target_Expansion
```

```{toctree}
:maxdepth: 1
:caption: Using your own data

_generated/05_Predict_on_Your_PFC_Data
_generated/06_Train_on_Your_Labeled_Data
_generated/User_data
```

```{toctree}
:maxdepth: 1
:caption: Reference

_generated/Manuscript_figures
```
