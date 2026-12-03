# Installation

The scientific examples were validated with **Python 3.12**. Exact package
versions are recorded in `release/environment.json`. Use a separate environment:

```bash
python -m venv .venv
# Activate .venv using your operating system's usual command.
python -m pip install -r requirements.txt
python -m ipykernel install --user --name coprojnet --display-name "Python (CoProjNet)"
jupyter lab notebooks/
```

Select **Python (CoProjNet)** in Jupyter. Notebook setup detects the repository
root when launched from `notebooks/`.

## Dependency sets

| File | Purpose |
|---|---|
| `requirements.txt` | Scientific runtime and Jupyter |
| `requirements-user-data.txt` | Runtime plus optional AnnData import for Tutorials 5–6 |
| `requirements-docs.txt` | Independent Sphinx/Read the Docs build environment |
| `requirements-validated.txt` | Exact author environment snapshot, including its CUDA-specific PyTorch build |

For your own `.h5ad` input:

```bash
python -m pip install -r requirements-user-data.txt
```

Choose a PyTorch build suited to your CPU/CUDA environment; the validated
snapshot records the original environment rather than a portable installer.
Prepared input folders do not require AnnData. See [Data](Data.md) for the
packs needed by each page and [User-data formats](docs/User_data.md) for imports.

## Devices and paths

CUDA is recommended for the full Tutorial 1 fit. CPU execution is supported;
the compact Tutorial 6 example also runs on CPU. Set overrides before the first
code cell:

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

Notebooks set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing PyTorch.
Select GPUs with `CUDA_VISIBLE_DEVICES` before launching the kernel. Restart
the kernel when changing the source checkout or CUDA settings.

## Rendering and documentation

The original CPU atlas renderer uses Numba, SciPy, Matplotlib and Pillow, with
verified meshes from pack 08. It needs no Blender, VTK, PyVista or display server.
Its first run compiles the Numba functions. Original image layers are included
where a tutorial assembles morphology or fluorescence evidence.

The documentation has a separate, lightweight environment and displays saved
Notebook outputs. See [the documentation guide](docs/README.md).
Only load trusted checkpoints: released historical models contain Python/NumPy metadata.
