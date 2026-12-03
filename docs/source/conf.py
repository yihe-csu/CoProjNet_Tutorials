"""Standard Read the Docs build; saved notebook outputs only."""
from pathlib import Path
import importlib.util
import os

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('tutorial_docs_build',ROOT/'tools/build_docs.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
builder.stage_documents(ROOT)
project='CoProjNet Tutorials'
author='CoProjNet authors'
copyright='2026, CoProjNet authors'
extensions=['myst_parser','nbsphinx','sphinx_rtd_theme']
source_suffix={'.md':'markdown','.rst':'restructuredtext'}
html_theme='sphinx_rtd_theme'
nbsphinx_execute='never'
nbsphinx_allow_errors=False
exclude_patterns=['_build','**/.ipynb_checkpoints']
html_static_path=['_static']
html_title='CoProjNet Tutorials'
html_baseurl=os.environ.get('READTHEDOCS_CANONICAL_URL','')
html_theme_options={'navigation_depth':3,'collapse_navigation':False}
html_show_sourcelink=False
html_copy_source=False
nbsphinx_prolog=r'''
.. only:: html

    :download:`Download this notebook <../_static/downloads/notebooks/{{ env.docname.split('/')[-1] }}.ipynb>`
'''
try:
    import pypandoc
    pandoc=Path(pypandoc.get_pandoc_path()).resolve()
    os.environ['PATH']=str(pandoc.parent)+os.pathsep+os.environ.get('PATH','')
except (ImportError,OSError):
    pass
