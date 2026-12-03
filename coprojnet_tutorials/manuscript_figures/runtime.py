"""Figure-input verification and compatibility imports."""
from pathlib import Path
import json
from .._shared import file_sha256 as sha256
from ..figure_export import export

def verify_inputs(directory):
    """Verify the prepared original panel data, without depending on author paths."""
    directory=Path(directory)
    manifest=directory/'input_manifest.json'
    if not manifest.is_file():
        raise FileNotFoundError(f'Missing manuscript figure data: {manifest}. Extract 08_manuscript_figure_data.zip; see Data.md.')
    records=json.loads(manifest.read_text())
    if isinstance(records,dict):records=records.get('files',records.get('inputs',[]))
    for record in records:
        filename=record.get('file',record.get('path'))
        if filename is None:raise ValueError('An input record has no file key')
        p=directory/filename
        if not p.resolve().is_relative_to(directory.resolve()):raise ValueError('Unsafe figure data path')
        if sha256(p)!=record['sha256']:raise ValueError(f'Manuscript figure input checksum mismatch: {filename}')
    return records

