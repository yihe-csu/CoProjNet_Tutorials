# Build and maintain the documentation

Sphinx, nbsphinx and the standard `sphinx_rtd_theme` render canonical notebooks,
their saved outputs and the Markdown guides. Edit `notebooks/`,
`coprojnet_tutorials/` and authored Markdown; generated copies are rebuilt.

## Local build

Use a separate Python 3.12 documentation environment:

```bash
python -m venv .venv-docs
# Activate .venv-docs using your operating system's usual command.
python -m pip install -r requirements-docs.txt
python tools/build_docs.py
python -m http.server 8000 --directory docs/_build/html
```

Open `http://localhost:8000`. Documentation builds require no model, scientific
data or Torch installation. Pandoc is supplied by the docs dependency set.
`nbsphinx_execute='never'` displays saved outputs without running a kernel.

## Canonical and generated locations

| Location | Responsibility |
|---|---|
| `notebooks/` | Six executable source tutorials with outputs |
| `coprojnet_tutorials/`, `vendor/CoProjNet/` | Runtime/plot helpers and the model snapshot |
| Root guides and `docs/*.md` | Installation, input and reference documentation |
| `docs/source/conf.py`, `index.md` | Theme and navigation |
| `docs/source/_generated/`, `_static/downloads/` | Ignored page/download copies |
| `docs/_build/` | Ignored Sphinx output and previous local builds |
| `author_artifacts/` | Ignored historical sources, path mappings and QA |

`tools/build_docs.py --stage-only` prepares page/download copies. A direct
Sphinx build also stages sources through `conf.py`. The regular build publishes
fresh HTML only after success and preserves the previous output locally.

## Release checks and hosting

```bash
python tools/prepare_release.py --check
python tools/prepare_release.py --export /absolute/path/to/new-public-copy
```

The export is a temporary clean-copy check, not another maintained source tree.
Commit public sources and `.readthedocs.yaml`; import the repository in Read the
Docs. The docs CI performs lightweight tests and a strict build. Generated files,
downloaded data, outputs and author records stay outside version control.

After runnable changes, validate the affected notebook in the scientific
environment, retain its outputs, refresh release checksums and rebuild the site.
Adding an ignore rule does not untrack files already committed to Git.
