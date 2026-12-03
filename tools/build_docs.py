"""Stage canonical sources and build standard Read the Docs HTML.

Never imports scientific modules or executes notebooks. Generated files are
ignored by Git and recreated from the canonical sources.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
PAGES=('Installation.md','Data.md')
GUIDES=('Manuscript_figures.md','User_data.md')

def _generated_target(source,relative):
    source=source.resolve()
    relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Unsafe generated path: {relative}')
    lexical=source/relative;target=lexical.resolve()
    if target!=lexical:
        raise ValueError(f'Redirected generated path: {relative}')
    allowed=[source/'_generated',source/'_static/downloads']
    if not any(target.is_relative_to(folder) for folder in allowed):
        raise ValueError(f'Path outside generated folders: {relative}')
    return target

def stage_documents(root=ROOT):
    """Generate pages/downloads while preserving source notebooks and outputs."""
    import nbformat
    root=Path(root).resolve();source=root/'docs/source';source.mkdir(parents=True,exist_ok=True)
    state=root/'docs/.staged-files.json'
    previous=json.loads(state.read_text(encoding='utf8')).get('files',[]) if state.exists() else []
    old_targets={str(r):_generated_target(source,r) for r in previous}
    generated=[]
    def write(relative,content):
        target=_generated_target(source,relative);target.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(content,bytes):target.write_bytes(content)
        else:target.write_text(content,encoding='utf8')
        generated.append(Path(relative).as_posix())
    def rewrite(text,notebook=False):
        for name in PAGES:text=text.replace('../'+name,name)
        for name in GUIDES:
            text=text.replace('../docs/'+name,name).replace('(docs/'+name,'('+name)
        text=text.replace('../coprojnet_tutorials/','../_static/downloads/coprojnet_tutorials/')
        text=text.replace('../release/','../_static/downloads/release/')
        text=text.replace('../configs/','../_static/downloads/configs/')
        if not notebook:text=text.replace('(release/','(../_static/downloads/release/')
        return text
    for p in sorted((root/'notebooks').glob('*.ipynb')):
        notebook=nbformat.read(p,4)
        for cell in notebook.cells:
            if cell.cell_type=='markdown':cell.source=rewrite(cell.source,True)
        write('_generated/'+p.name,nbformat.writes(notebook))
        write('_static/downloads/notebooks/'+p.name,p.read_bytes())
    for name in PAGES:write('_generated/'+name,rewrite((root/name).read_text(encoding='utf8')))
    for name in GUIDES:write('_generated/'+name,rewrite((root/'docs'/name).read_text(encoding='utf8')))
    for folder,pattern in [('coprojnet_tutorials','*.py'),('release','*'),('configs','*.json')]:
        for p in sorted((root/folder).rglob(pattern)):
            if p.is_file() and '__pycache__' not in p.parts:
                write('_static/downloads/'+p.relative_to(root).as_posix(),p.read_bytes())
    for relative,target in old_targets.items():
        if relative not in generated and target.is_file():target.unlink()
    details={r:hashlib.sha256((source/r).read_bytes()).hexdigest() for r in generated}
    state.write_text(json.dumps(dict(files=generated,sha256=details),indent=2),encoding='utf8')
    return dict(file_count=len(generated),notebooks=len(list((root/'notebooks').glob('*.ipynb'))))

def build_site(root=ROOT,builder='html'):
    """Publish a fresh successful build; retain the previous build locally."""
    if builder not in ['html','dirhtml','linkcheck']:raise ValueError(builder)
    root=Path(root).resolve();build_root=root/'docs/_build'
    if build_root.resolve()!=build_root:raise ValueError('Redirected build directory')
    build_root.mkdir(parents=True,exist_ok=True)
    stamp=uuid4().hex[:8]
    # A short staging name also supports deeply nested Windows checkouts.
    fresh=build_root/'.new'
    if fresh.exists():
        failed=build_root/'_previous'/f'incomplete-{stamp}'
        failed.parent.mkdir(parents=True,exist_ok=True);fresh.rename(failed)
    subprocess.run([sys.executable,'-m','sphinx','-b',builder,'-W','--keep-going',
        str(root/'docs/source'),str(fresh)],check=True)
    output=build_root/builder
    if output.exists():
        previous=build_root/'_previous'/f'{builder}-{stamp}'
        previous.parent.mkdir(parents=True,exist_ok=True)
        output.rename(previous)
    fresh.rename(output)
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-only',action='store_true')
    parser.add_argument('--builder',default='html',choices=['html','dirhtml','linkcheck'])
    args=parser.parse_args();result=stage_documents()
    print(f"Staged {result['notebooks']} canonical notebooks and {result['file_count']} generated files.")
    if not args.stage_only:
        output=build_site(ROOT,args.builder)
        print(f'Published fresh documentation build: {output}')

if __name__=='__main__':main()
