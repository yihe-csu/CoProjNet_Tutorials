"""Cell-ID aligned user inputs, explicit measurement definitions and group splits."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy import sparse
from ._shared import resolve_project,file_sha256


def setup_user_project(project_root=None):
    return resolve_project(project_root)

@dataclass(frozen=True)
class UserDataset:
    expression: object
    coordinates: np.ndarray
    cells: pd.DataFrame
    genes: tuple
    coordinate_names: tuple
    targets: tuple
    labels: object
    definition: dict


def validate_dataset(data,require_labels=False):
    x=data.expression;z=np.asarray(data.coordinates);n=len(data.cells)
    for names,kind in [(data.genes,'genes'),(data.coordinate_names,'coordinates')]:
        if not names or len(set(names))!=len(names) or not all(isinstance(v,str) and v.strip() for v in names):
            raise ValueError(f'Unique nonempty {kind} names are required')
    if not hasattr(x,'shape') or x.shape!=(n,len(data.genes)) or not n:raise ValueError('Expression rows/features do not match metadata')
    if z.shape!=(n,len(data.coordinate_names)):raise ValueError('Coordinate shape does not match metadata')
    if 'cell_id' not in data.cells or data.cells.cell_id.isna().any() or data.cells.cell_id.astype(str).str.strip().eq('').any() or data.cells.cell_id.astype(str).duplicated().any():
        raise ValueError('cell_id must be complete, nonempty and unique')
    if 'section_id' not in data.cells or data.cells.section_id.isna().any() or data.cells.section_id.astype(str).str.strip().eq('').any():
        raise ValueError('section_id must identify every cell; use a single explicit section ID for a single-section sample')
    if 'animal_id' in data.cells and (data.cells.animal_id.isna().any() or data.cells.animal_id.astype(str).str.strip().eq('').any()):
        raise ValueError('animal_id must be complete when the column is supplied')
    values=x.data if sparse.issparse(x) else np.asarray(x)
    if not np.isfinite(values).all() or (values<0).any() or not np.isfinite(z).all():raise ValueError('Expression must be finite/nonnegative and coordinates finite')
    with np.errstate(over='ignore',invalid='ignore'):
        if not np.isfinite(values.astype(np.float32)).all() or not np.isfinite(z.astype(np.float32)).all():raise ValueError('Values must remain finite in the model float32 representation')
    if sparse.issparse(x):
        compact=x.copy();compact.sum_duplicates()
        if not np.isfinite(compact.data).all():raise ValueError('Invalid summed sparse expression')
    for kind,keys in [('expression',['id','unit','normalization']),('coordinates',['id','unit','frame'])]:
        if any(not isinstance(data.definition.get(kind,{}).get(k),str) or not data.definition[kind][k].strip() for k in keys):
            raise ValueError(f'Explicit {kind} definition is required: {keys}')
    if not data.definition.get('dataset_id'):raise ValueError('dataset_id is required')
    if require_labels and data.labels is None:raise ValueError('Supervised training requires measured projection labels')
    if data.labels is not None:
        y=np.asarray(data.labels)
        if not data.targets or len(set(data.targets))!=len(data.targets) or not all(isinstance(v,str) and v.strip() for v in data.targets):raise ValueError('Unique target names are required')
        if y.shape!=(n,len(data.targets)) or not np.isfinite(y).all() or not np.isin(y,[0,1]).all():
            raise ValueError('This training route requires fully observed binary labels; missing/unassayed labels are not zero')
        if not data.definition.get('label_definition'):raise ValueError('Describe the measured projection labels')
    return dict(cells=n,genes=len(data.genes),coordinates=len(data.coordinate_names),targets=len(data.targets),labels_available=data.labels is not None)

def aligned_inputs(data,genes,coordinate_names,rows=None):
    genes=tuple(genes);coordinate_names=tuple(coordinate_names)
    if len(set(genes))!=len(genes) or len(set(coordinate_names))!=len(coordinate_names):raise ValueError('Duplicate requested features')
    missing=set(genes)-set(data.genes);missing_z=set(coordinate_names)-set(data.coordinate_names)
    if missing or missing_z:raise ValueError(f'Missing measured genes {sorted(missing)} or coordinates {sorted(missing_z)}')
    rows=np.arange(len(data.cells)) if rows is None else np.asarray(rows)
    x=data.expression[rows][:,[data.genes.index(g) for g in genes]]
    x=x.toarray() if sparse.issparse(x) else np.asarray(x)
    z=data.coordinates[rows][:,[data.coordinate_names.index(c) for c in coordinate_names]]
    return np.asarray(x,dtype=np.float32),np.asarray(z,dtype=np.float32)

def input_fingerprint(data,genes,coordinate_names):
    validate_dataset(data)
    order=np.argsort(data.cells.cell_id.astype(str).to_numpy(),kind='stable')
    header=dict(genes=list(genes),coordinates=list(coordinate_names),cell_ids=data.cells.cell_id.astype(str).iloc[order].tolist())
    h=hashlib.sha256(json.dumps(header,sort_keys=True,separators=(',',':')).encode())
    for start in range(0,len(order),1024):
        x,z=aligned_inputs(data,genes,coordinate_names,order[start:start+1024])
        h.update(np.ascontiguousarray(x,dtype='<f4').tobytes());h.update(np.ascontiguousarray(z,dtype='<f4').tobytes())
    return h.hexdigest()

def save_user_dataset(data,directory):
    validate_dataset(data);p=Path(directory)
    if p.exists() and any(p.iterdir()):raise FileExistsError('Choose an empty user-data output directory')
    p.mkdir(parents=True,exist_ok=True)
    sparse.save_npz(p/'expression.npz',sparse.csr_matrix(data.expression,dtype=np.float32))
    np.save(p/'coordinates.npy',np.asarray(data.coordinates,dtype=np.float64),allow_pickle=False)
    data.cells.to_csv(p/'cells.csv',index=False)
    pd.DataFrame(dict(gene_name=list(data.genes))).to_csv(p/'features.csv',index=False)
    definition={**data.definition,'genes':list(data.genes),'coordinate_names':list(data.coordinate_names),'targets':list(data.targets)}
    (p/'dataset.json').write_text(json.dumps(definition,indent=2),encoding='utf8')
    if data.labels is not None:
        labels=pd.DataFrame(data.labels,columns=data.targets);labels.insert(0,'cell_id',data.cells.cell_id.astype(str).to_numpy())
        labels.to_csv(p/'labels.csv',index=False)
    files={f.name:file_sha256(f) for f in sorted(p.iterdir()) if f.is_file()}
    (p/'input_manifest.json').write_text(json.dumps(files,indent=2),encoding='utf8')
    return p

def load_user_dataset(directory):
    p=Path(directory)
    if (p/'input_manifest.json').exists():
        for name,expected in json.loads((p/'input_manifest.json').read_text()).items():
            if Path(name).name!=name or file_sha256(p/name)!=expected:raise ValueError('User input checksum mismatch: '+name)
    definition=json.loads((p/'dataset.json').read_text());cells=pd.read_csv(p/'cells.csv',dtype=str)
    genes=tuple(pd.read_csv(p/'features.csv',dtype=str).gene_name)
    if list(genes)!=definition['genes']:raise ValueError('Feature schema differs from dataset definition')
    targets=tuple(definition.get('targets',[]));labels=None
    if (p/'labels.csv').exists():
        lab=pd.read_csv(p/'labels.csv',dtype={'cell_id':str})
        if lab.cell_id.duplicated().any() or set(lab.cell_id)!=set(cells.cell_id) or set(lab.columns)-{'cell_id'}!=set(targets):raise ValueError('Labels require one-to-one cell IDs and exact target names')
        labels=lab.set_index('cell_id').loc[cells.cell_id,list(targets)].to_numpy(dtype=np.float32)
    data=UserDataset(sparse.load_npz(p/'expression.npz'),np.load(p/'coordinates.npy',allow_pickle=False),cells,genes,
        tuple(definition['coordinate_names']),targets,labels,definition)
    validate_dataset(data);return data

def from_h5ad(path,*,coordinate_columns,definition,target_columns=(),layer=None,section_key='section_id',animal_key=None,region_key=None):
    """Import an explicitly selected assay/layer; no normalization or registration."""
    import anndata as ad
    a=ad.read_h5ad(path,backed='r')
    try:
        obs=a.obs.copy();genes=tuple(map(str,a.var_names))
        for col in [*coordinate_columns,*target_columns,section_key,*([animal_key] if animal_key else []),*([region_key] if region_key else [])]:
            if col not in obs:raise ValueError('Missing h5ad observation column: '+col)
        for col in [section_key,*([animal_key] if animal_key else [])]:
            if obs[col].isna().any() or obs[col].astype(str).str.strip().eq('').any():raise ValueError('Missing h5ad grouping identity: '+col)
        matrix=a.X if layer is None else a.layers[layer]
        matrix=matrix.to_memory() if hasattr(matrix,'to_memory') else matrix[:]
        cells=pd.DataFrame(dict(cell_id=list(map(str,a.obs_names)),section_id=obs[section_key].astype(str).to_numpy()))
        if animal_key:cells['animal_id']=obs[animal_key].astype(str).to_numpy()
        if region_key:cells['source_region']=obs[region_key].astype(str).to_numpy()
        data=UserDataset(sparse.csr_matrix(matrix),obs[list(coordinate_columns)].to_numpy(float),cells,genes,tuple(coordinate_columns),tuple(target_columns),
            obs[list(target_columns)].to_numpy(float) if target_columns else None,definition)
        validate_dataset(data);return data
    finally:a.file.close()

def split_groups(data,group_key,validation_groups,test_groups):
    if group_key not in data.cells or data.cells[group_key].isna().any() or data.cells[group_key].astype(str).str.strip().eq('').any():raise ValueError('Complete grouping metadata required')
    groups=data.cells[group_key].astype(str);validation=set(map(str,validation_groups));test=set(map(str,test_groups));all_groups=set(groups)
    if not validation or not test or validation&test or not (validation|test)<=all_groups or not all_groups-(validation|test):
        raise ValueError('Specify present, disjoint validation/test groups and retain training groups')
    return np.where(groups.isin(validation),'validation',np.where(groups.isin(test),'test','train'))

def select_section_rows(data,available_rows=None):
    """Select a complete section from allowed rows, using animal+section IDs."""
    validate_dataset(data);rows=np.arange(len(data.cells)) if available_rows is None else np.asarray(available_rows,dtype=np.int64)
    if rows.ndim!=1 or not len(rows) or (rows<0).any() or (rows>=len(data.cells)).any():raise ValueError('Valid held-out row indices required')
    first=data.cells.iloc[rows[0]];mask=data.cells.section_id.astype(str).eq(str(first.section_id))
    if 'animal_id' in data.cells:mask &= data.cells.animal_id.astype(str).eq(str(first.animal_id))
    selected=np.flatnonzero(mask)
    if not set(selected)<=set(rows):raise ValueError('The selected animal/section is not entirely held out')
    return selected
