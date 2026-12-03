"""Shared filesystem, numeric preprocessing and display utilities."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import hashlib
import os
import sys


def resolve_project(project_root=None, *, require_common=False):
    """Locate one source checkout while allowing independent user-data folders."""
    root=Path(project_root or os.environ.get('COPROJNET_TUTORIAL_ROOT',Path.cwd())).resolve()
    root=next((p for p in [root,*root.parents] if (p/'coprojnet_tutorials').is_dir()),root)
    bundled=root/'vendor/CoProjNet'
    code=Path(os.environ.get('COPROJNET_CODE_ROOT',bundled if bundled.is_dir() else root.parent/'CoProjNet-main-github')).resolve()
    if not (code/'src/model.py').is_file():
        raise FileNotFoundError('Set COPROJNET_CODE_ROOT to a compatible CoProjNet source checkout.')
    for name,module in list(sys.modules.items()):
        if name!='src' and not name.startswith('src.'):continue
        paths=list(getattr(module,'__path__',()))
        if getattr(module,'__file__',None):paths.append(module.__file__)
        if not paths or any(not Path(path).resolve().is_relative_to(code) for path in paths):
            raise RuntimeError('Restart the kernel before changing the CoProjNet checkout.')
    sys.path[:]=[str(code),*[path for path in sys.path if path!=str(code)]]
    data=Path(os.environ.get('COPROJNET_TUTORIAL_DATA',root/'data')).resolve()
    out=Path(os.environ.get('COPROJNET_TUTORIAL_OUTPUT',root/'outputs')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if require_common and not (data/'common/metadata.parquet').is_file():
        raise FileNotFoundError('Extract the common input pack under the data folder; see Data.md.')
    return root,data,out


def file_sha256(path):
    """Hash files in bounded chunks rather than materializing their bytes."""
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def standardization_statistics(values):
    """Float64 training statistics, with unit scale for constant columns."""
    import numpy as np
    values=np.asarray(values)
    mean=values.mean(0,dtype=np.float64)
    std=values.std(0,dtype=np.float64)
    std[std==0]=1
    return mean,std


def standardize_pair(x,z,xm,xs,zm,zs):
    """Preserve archived float32→float64 standardization→float32 cast order."""
    import numpy as np
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        a=((np.asarray(x,dtype=np.float32).astype(np.float64)-xm)/xs).astype(np.float32)
        b=((np.asarray(z,dtype=np.float32).astype(np.float64)-zm)/zs).astype(np.float32)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite model inputs')
    return np.ascontiguousarray(a),np.ascontiguousarray(b)


def percent_label(count,total,places=1):
    """Round exact count ratios with the figure's half-up convention."""
    value=Decimal(int(count))*Decimal(100)/Decimal(int(total))
    rounded=value.quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    return f'{rounded:.{places}f}%'
