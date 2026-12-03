"""Refresh public source checksums, validate them, or export a clean source tree."""
from pathlib import Path
import argparse
import csv
import json
import runpy
import shutil

ROOT=Path(__file__).resolve().parents[1]
# Load the stdlib-only helper without importing scientific package __init__.
file_sha256=runpy.run_path(str(ROOT/'coprojnet_tutorials/_shared.py'))['file_sha256']
TOP_FILES={'.gitignore','.gitattributes','.readthedocs.yaml','README.md','Installation.md','Data.md','LICENSE','CITATION.cff'}
TOP_DIRS={'notebooks','coprojnet_tutorials','vendor','docs','configs','release','tests','tools','.github'}
SOURCE_TYPES={
    'notebooks':{'.ipynb'},'coprojnet_tutorials':{'.py'},
    'vendor':{'.py','.md'},'docs':{'.md','.py','.png','.svg','.jpg','.css','.js'},
    'configs':{'.json'},'release':{'.csv','.json','.md'},
    'tests':{'.py'},'tools':{'.py'},'.github':{'.yml','.yaml'},
}
MANIFEST='release/source_manifest.csv'


def public_files(root=ROOT):
    """Select authored release sources; reject redirected source files."""
    root=Path(root).resolve()
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root);name=rel.as_posix()
        if not p.is_file():continue
        if rel.parts[0] not in TOP_DIRS and name not in TOP_FILES and not (len(rel.parts)==1 and name.startswith('requirements') and p.suffix=='.txt'):continue
        if rel.parts[0] in SOURCE_TYPES and p.suffix not in SOURCE_TYPES[rel.parts[0]] and p.name not in {'LICENSE','NOTICE'}:continue
        if any(x in rel.parts for x in ('__pycache__','.ipynb_checkpoints','.pytest_cache','.doctrees')):continue
        if name.startswith(('docs/_build/','docs/source/_generated/','docs/source/_static/downloads/')) or name=='docs/.staged-files.json':continue
        if p.is_symlink() or not p.resolve().is_relative_to(root):raise ValueError(f'Redirected public source: {name}')
        yield p


def _csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle);return reader.fieldnames,list(reader)


def _write_csv(path,columns,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def refresh(root=ROOT):
    """Explicitly refresh current portable-module and source hashes."""
    root=Path(root).resolve()
    panel=root/'release/manuscript_panel_manifest.csv'
    if panel.exists():
        columns,rows=_csv(panel)
        for row in rows:
            path=(root/row['portable_module']).resolve()
            if not path.is_relative_to(root) or not path.is_file():raise ValueError('Missing or outside plotting module')
            row['portable_module_sha256']=file_sha256(path)
        _write_csv(panel,columns,rows)
    for p in (root/'release/figure_provenance').glob('*.json'):
        data=json.loads(p.read_text(encoding='utf8'))
        def update(value):
            if isinstance(value,dict):
                candidate=value.get('file') or value.get('path') or value.get('module')
                if isinstance(candidate,str) and 'sha256' in value:
                    path=(root/candidate).resolve()
                    if path.is_relative_to(root) and path.is_file():
                        value['sha256']=file_sha256(path)
                        if 'bytes' in value:value['bytes']=path.stat().st_size
                for child in value.values():update(child)
            elif isinstance(value,list):
                for child in value:update(child)
        update(data);p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    rows=[dict(file=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=file_sha256(p))
          for p in public_files(root) if p.relative_to(root).as_posix()!=MANIFEST]
    _write_csv(root/MANIFEST,['file','bytes','sha256'],rows)
    return len(rows)


def check_release(root=ROOT):
    """Return actionable errors; never silently rewrite metadata."""
    root=Path(root).resolve();errors=[];manifest=root/MANIFEST
    if not manifest.is_file():return ['Missing release/source_manifest.csv; run --refresh after reviewing changes.']
    _,rows=_csv(manifest);seen=set()
    for row in rows:
        name=row['file'];path=(root/name).resolve()
        if name in seen:errors.append(f'Duplicate manifest source: {name}')
        seen.add(name)
        if not path.is_relative_to(root):errors.append(f'Outside manifest source: {name}');continue
        if not path.is_file():errors.append(f'Missing source: {name}');continue
        if path.stat().st_size!=int(row['bytes']) or file_sha256(path)!=row['sha256']:errors.append(f'Source changed: {name}')
    actual={p.relative_to(root).as_posix() for p in public_files(root)}-{MANIFEST}
    for name in sorted(actual-seen):errors.append(f'Unlisted public source: {name}')
    for name in sorted(seen-actual):errors.append(f'Manifest entry outside public selection: {name}')
    panel=root/'release/manuscript_panel_manifest.csv'
    if panel.exists():
        _,records=_csv(panel)
        for row in records:
            path=(root/row['portable_module']).resolve()
            if not path.is_relative_to(root) or not path.is_file() or file_sha256(path)!=row['portable_module_sha256']:
                errors.append(f'Stale plotting module: {row["portable_module"]}')
    for p in (root/'release').rglob('*'):
        if p.is_file() and p.suffix in ('.csv','.json','.md'):
            text=p.read_text(encoding='utf8')
            if any(s in text for s in ('/home/heyi','CPU_heyi','E:\\Jupyter_lab_root','F:/CoProjNet')):
                errors.append(f'Author-local source pointer: {p.relative_to(root)}')
    for name in ('README.md','LICENSE','CITATION.cff','vendor/CoProjNet/LICENSE'):
        if not (root/name).is_file():errors.append(f'Missing release file: {name}')
    notebooks=sorted((root/'notebooks').glob('*.ipynb'))
    if len(notebooks)!=6:errors.append('Expected six canonical tutorial notebooks')
    return errors


def export_public(root,destination):
    """Copy to a new external directory; no overwrite or deletion operations."""
    root=Path(root).resolve();destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError(f'Export destination already exists: {destination}')
    if destination.is_relative_to(root) or root.is_relative_to(destination):raise ValueError('Export to a new directory outside the source tree')
    errors=check_release(root)
    if errors:raise ValueError('\n'.join(errors))
    paths=list(public_files(root));destination.mkdir(parents=True)
    for path in paths:
        target=destination/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        if file_sha256(path)!=file_sha256(target):raise RuntimeError('Export checksum mismatch')
    return dict(files=len(paths),bytes=sum(p.stat().st_size for p in paths),destination=str(destination))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--refresh',action='store_true');group.add_argument('--check',action='store_true');group.add_argument('--export',type=Path)
    args=parser.parse_args()
    if args.refresh:print(f'Refreshed {refresh()} source records.')
    elif args.export:print(json.dumps(export_public(ROOT,args.export),indent=2))
    else:
        errors=check_release()
        if errors:raise SystemExit('\n'.join(errors))
        print('Public source, plotting checksums and portable metadata: PASS')

if __name__=='__main__':main()
