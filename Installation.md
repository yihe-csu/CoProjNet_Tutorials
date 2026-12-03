# Installation

The scientific examples were validated with **Python 3.12** (Python 3.10+ supported). Use a dedicated environment:

```bash
python -m venv .venv
# Activate .venv using your operating system's usual command.
python -m pip install -r requirements.txt
python -m ipykernel install --user --name coprojnet --display-name "Python (CoProjNet)"
jupyter lab notebooks/
```

Select **Python (CoProjNet)** in Jupyter. Notebook setup detects the repository root automatically when launched from `notebooks/`.

## Dependency sets

| File | Purpose |
|---|---|
| `requirements.txt` | Full scientific runtime, Jupyter, 3D CPU renderers, and optional `.h5ad` (`anndata`) import |
| `requirements-docs.txt` | Lightweight Sphinx / Read the Docs build environment (no scientific dependencies needed) |

Choose a PyTorch build suited to your CPU/CUDA platform. See [Data](Data.md) for the input packs needed by each page and [User-data formats](docs/User_data.md) for preparing your own cohorts.

## Execution modes and outputs

Each notebook preserves its executed outputs for reading and writes regenerated tables/figures under `outputs/tutorialN/`.

| Tutorial | Default execution | Optional control |
|---|---|---|
| 1 | Train fold 0 / seed 42; evaluate 5-fold × 3-seed OOF | `RUN_TRAINING = False` |
| 2 | Compare saved input and query ablation models | `RUN_OPTIONAL_TRAINING` |
| 3 | 3D/2D spatial maps, local AUROC, and external MERFISH | — |
| 4 | Reference transfer, consensus, spatial/regional maps, and anatomy | `RUN_OPTIONAL_TRAINING` |
| 5 | Contract check, frozen scoring, and Top-100 shortlisting | Input/checkpoint/target overrides |
| 6 | Compact 17-gene / 2D / 3-target training, reload, and evaluation | Input folder + split JSON |

## Devices and paths

CUDA is recommended for full Tutorial 1 training; CPU execution is supported (and used for the compact Tutorial 6 example). Set overrides before the first code cell:

```python
import os
os.environ['COPROJNET_TUTORIAL_DATA'] = '/absolute/path/to/prepared/data'
os.environ['COPROJNET_TUTORIAL_OUTPUT'] = '/absolute/path/to/my/outputs'
os.environ['COPROJNET_TRAIN_DEVICE'] = 'cpu'
os.environ['COPROJNET_CPU_THREADS'] = '4'
# Optional source/repository overrides:
# os.environ['COPROJNET_CODE_ROOT'] = '/absolute/path/to/CoProjNet'
# os.environ['COPROJNET_TUTORIAL_ROOT'] = '/absolute/path/to/CoProjNet_Tutorials'
```

Notebooks set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch. Select GPUs with `CUDA_VISIBLE_DEVICES` before launching the kernel, and restart the kernel when changing checkout or CUDA settings.

## Offline 3D rendering and checkpoint safety

The CPU atlas renderer uses Numba, SciPy, Matplotlib, and Pillow with verified meshes from pack 08—no Blender, VTK, PyVista, or display server is required (the first run compiles the Numba kernels). Only load checkpoints from trusted sources: released checkpoints contain Python/NumPy metadata.
