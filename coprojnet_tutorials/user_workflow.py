"""User-data I/O, input-contract compatibility, frozen inference, and supervised training."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse
from .core import resolve_project, file_sha256, standardization_statistics, standardize_pair


# --- Portable user dataset format and .h5ad import ---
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


# --- Checkpoint-bound compatibility checks and frozen inference ---
def display_target(contract,requested=None):
    targets=contract['target_names']
    selected=requested or ('BLA-I' if 'BLA-I' in targets else targets[0])
    if selected not in targets:raise ValueError('Select a display target from the loaded model: '+', '.join(targets))
    return selected

def check_compatibility(data,contract):
    errors=[]
    try:validate_dataset(data)
    except (ValueError,TypeError) as e:errors.append(str(e))
    required=tuple(contract['feature_names']);coordinates=tuple(contract['coordinate_names'])
    missing=sorted(set(required)-set(data.genes));missing_z=sorted(set(coordinates)-set(data.coordinate_names))
    if missing:errors.append('Required genes were not measured')
    if missing_z:errors.append('Required coordinate axes are absent')
    profiles=(data.definition.get('expression')==contract.get('expression_definition') and data.definition.get('coordinates')==contract.get('coordinate_definition'))
    fingerprint=input_fingerprint(data,required,coordinates) if not errors else None
    source_match=fingerprint is not None and fingerprint in contract.get('verified_source_fingerprints',[])
    kind=contract.get('contract_kind','original_source')
    own_model=(kind=='user_supervised' and profiles and not contract.get('unresolved'))
    allowed=not errors and profiles and (source_match or own_model)
    return dict(structural_pass=not errors,errors=errors,missing_genes=missing,extra_genes=sorted(set(data.genes)-set(required)),
        missing_coordinates=missing_z,gene_indices=[data.genes.index(g) for g in required] if not missing else [],
        coordinate_indices=[data.coordinate_names.index(c) for c in coordinates] if not missing_z else [],
        definition_match=profiles,source_fingerprint_match=source_match,input_fingerprint=fingerprint,
        inference_allowed=bool(allowed),external_deployment_allowed=False,definition_compatible_user_model=bool(not errors and own_model),
        allowed_scope='verified_source_replay' if allowed and source_match else ('compatible_user_model' if allowed else 'requires_input_resolution'),
        unresolved=[] if own_model else contract.get('unresolved',[]))

def load_contract(path):
    contract=json.loads(Path(path).read_text(encoding='utf8'))
    for names in ['feature_names','coordinate_names','target_names']:
        values=contract[names]
        if not values or len(set(values))!=len(values) or not all(isinstance(v,str) and v.strip() for v in values):raise ValueError('Invalid contract schema: '+names)
    return contract

def load_pretrained(checkpoint,contract_path,device='cpu'):
    """Load only trusted, SHA-bound format2 weights and validated preprocessing."""
    from src.model import load_coprojnet_checkpoint
    contract=load_contract(contract_path);checkpoint=Path(checkpoint)
    if file_sha256(checkpoint)!=contract['checkpoint_sha256']:raise ValueError('Checkpoint does not match input contract')
    model,payload=load_coprojnet_checkpoint(checkpoint,device=device)
    for ck,key in [('feature_names','input_dim'),('coordinate_names','coordinate_dim'),('target_names','num_targets')]:
        if list(payload[ck])!=contract[ck] or payload['model_config'][key]!=len(contract[ck]):raise ValueError('Checkpoint feature/target order differs from contract')
    if payload.get('input_preprocessing',{}).get('coordinate_columns')!=contract['coordinate_names']:raise ValueError('Coordinate preprocessing order mismatch')
    vectors=[(payload['standardization_mean'],len(contract['feature_names']),False),
        (payload['standardization_std'],len(contract['feature_names']),True),
        (payload['input_preprocessing']['coordinate_mean'],len(contract['coordinate_names']),False),
        (payload['input_preprocessing']['coordinate_std'],len(contract['coordinate_names']),True)]
    for vector,width,positive in vectors:
        a=np.asarray(vector)
        if a.shape!=(width,) or not np.isfinite(a).all() or (positive and (a<=0).any()):raise ValueError('Invalid saved standardization')
    return model,payload,contract

def predict_dataset(data,model,payload,contract,device='cpu',batch_size=256):
    import torch
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<=0:raise ValueError('Positive integer batch_size required')
    report=check_compatibility(data,contract)
    if not report['inference_allowed']:raise ValueError('Input compatibility unresolved: '+json.dumps(report))
    model.to(device).eval();scores=[];before=model.adjacency.detach().cpu().clone()
    xm=np.asarray(payload['standardization_mean']);xs=np.asarray(payload['standardization_std'])
    pre=payload['input_preprocessing'];zm=np.asarray(pre['coordinate_mean']);zs=np.asarray(pre['coordinate_std'])
    with torch.inference_mode():
        for start in range(0,len(data.cells),batch_size):
            rows=np.arange(start,min(start+batch_size,len(data.cells)))
            x,z=aligned_inputs(data,contract['feature_names'],contract['coordinate_names'],rows)
            x=np.ascontiguousarray((x.astype(np.float64)-xm)/xs,dtype=np.float32)
            z=np.ascontiguousarray((z.astype(np.float64)-zm)/zs,dtype=np.float32)
            if not np.isfinite(x).all() or not np.isfinite(z).all():raise ValueError('Nonfinite standardized inputs')
            scores.append(model(torch.from_numpy(x).to(device),torch.from_numpy(z).to(device)).sigmoid().cpu().numpy())
    if not torch.equal(before,model.adjacency.detach().cpu()):raise RuntimeError('Frozen graph changed during inference')
    result=pd.DataFrame(np.concatenate(scores),columns=contract['target_names']);result.insert(0,'cell_id',data.cells.cell_id.astype(str).to_numpy())
    if not np.isfinite(result.iloc[:,1:].to_numpy()).all():raise ValueError('Invalid output scores')
    return result,report


# --- Dimension-configurable supervised user training ---
def prepare_training(data,split,group_key):
    from src.data import TrainingData,StandardizationStats
    validate_dataset(data,require_labels=True);split=np.asarray(split)
    if split.shape!=(len(data.cells),) or set(split)!={'train','validation','test'}:raise ValueError('Complete train/validation/test assignments are required')
    if group_key not in data.cells or data.cells[group_key].isna().any() or data.cells[group_key].astype(str).str.strip().eq('').any():raise ValueError('Complete grouping metadata required')
    assignments=pd.DataFrame(dict(group=data.cells[group_key].astype(str),split=split))
    if assignments.groupby('group').split.nunique().gt(1).any():raise ValueError('A group occurs in multiple splits')
    indices={k:np.flatnonzero(split==k) for k in ['train','validation','test']}
    x,z=aligned_inputs(data,data.genes,data.coordinate_names)
    for key in ['train','validation']:
        if not np.all((data.labels[indices[key]].sum(0)>0)&(data.labels[indices[key]].sum(0)<len(indices[key]))):
            raise ValueError(f'Each target requires positive and negative cells in {key}')
    def stats(a,names):
        mean,std=standardization_statistics(a[indices['train']])
        return StandardizationStats(mean,std,tuple(names))
    xs=stats(x,data.genes);zs=stats(z,data.coordinate_names)
    tr=indices['train'];va=indices['validation']
    xtr,ztr=standardize_pair(x[tr],z[tr],xs.mean,xs.std,zs.mean,zs.std)
    xva,zva=standardize_pair(x[va],z[va],xs.mean,xs.std,zs.mean,zs.std)
    td=TrainingData(xtr,ztr,data.labels[tr].astype(np.float32),tr,
        xva,zva,data.labels[va].astype(np.float32),va,indices['test'],tuple(data.genes),tuple(data.targets),tuple(data.coordinate_names),xs,zs,
        dict(bundle_dir=data.definition['dataset_id'],group_key=group_key,dataset_definition=data.definition,
            input_fingerprint=input_fingerprint(data,data.genes,data.coordinate_names),split_counts={k:len(v) for k,v in indices.items()}))
    return td

def fit_user_model(data,split,output_dir,*,group_key='section_id',seed=42,max_epochs=60,patience=10,device=None,model_options=None):
    import torch
    from src.data import make_dataloaders
    from src.graph import GraphBuildConfig,build_coprojection_graph
    from src.model import CoProjNet
    from src.losses import CoProjNetLoss
    from src.train import TrainingConfig,set_global_seed,fit_model,save_training_artifacts
    out=Path(output_dir)
    if out.exists():raise FileExistsError('Choose a new output directory for this fit')
    td=prepare_training(data,split,group_key)
    options=dict(model_options or {})
    if any(k in options for k in ['input_dim','coordinate_dim','num_targets']):raise ValueError('Input/output dimensions are derived from the user dataset')
    tc=TrainingConfig(seed=seed,max_epochs=max_epochs,patience=patience)
    graph_config=GraphBuildConfig(threshold=.2)
    graph=build_coprojection_graph(td.y_train,graph_config)
    set_global_seed(seed)
    model=CoProjNet(graph.gcn_adjacency,input_dim=len(data.genes),coordinate_dim=len(data.coordinate_names),num_targets=len(data.targets),**options)
    device=device or os.environ.get('COPROJNET_TRAIN_DEVICE') or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(int(os.environ.get('COPROJNET_CPU_THREADS','4')))
    loaders=make_dataloaders(td,tc.batch_size,seed,pin_memory=str(device).startswith('cuda'))
    def progress(r,best):
        if r.epoch==1 or r.epoch%10==0:print(f'Epoch {r.epoch}: validation AUPRC {r.validation_macro_auprc:.4f}; best epoch {best}',flush=True)
    result=fit_model(model,*loaders,target_names=data.targets,config=tc,criterion=CoProjNetLoss(gamma_neg=2.,ranking_weight=.05),device=device,epoch_callback=progress)
    save_training_artifacts(result,out,model_config=model.get_config(),training_config=tc,data=td,run_id=out.name,device=device,
        run_config=dict(training_route='supervised_user_data',group_key=group_key,graph=asdict(graph_config)))
    np.savez_compressed(out/'training_graph.npz',conditional=graph.statistics.conditional_probability,adjacency=graph.gcn_adjacency)
    assignments=data.cells.copy();assignments['split']=split;assignments.to_csv(out/'cell_splits.csv',index=False)
    contract=dict(contract_version=1,contract_kind='user_supervised',checkpoint_sha256=file_sha256(out/'best_checkpoint.pt'),
        feature_names=list(data.genes),coordinate_names=list(data.coordinate_names),target_names=list(data.targets),
        expression_definition=data.definition['expression'],coordinate_definition=data.definition['coordinates'],label_definition=data.definition['label_definition'],
        verified_source_fingerprints=[],unresolved=[],external_semantics_resolved=False,
        scope='Inputs declared compatible with this newly trained model; biological transfer/calibration requires evaluation in the intended cohort')
    (out/'input_contract.json').write_text(json.dumps(contract,indent=2),encoding='utf8')
    record=dict(dimensions=dict(genes=len(data.genes),coordinates=len(data.coordinate_names),targets=len(data.targets)),seed=seed,
        best_epoch=result.best_epoch,validation_macro_auprc=result.best_validation_macro_auprc,epochs=len(result.history),
        elapsed_seconds=result.elapsed_seconds,device=str(device),checkpoint_sha256=contract['checkpoint_sha256'],test_used_for_selection=False)
    (out/'fit_summary.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    return record,out

def evaluate_predictions(data,predictions,rows):
    from sklearn.metrics import average_precision_score,roc_auc_score
    validate_dataset(data,require_labels=True);rows=np.asarray(rows)
    if predictions.cell_id.duplicated().any():raise ValueError('Duplicate prediction IDs')
    if not set(data.cells.cell_id.iloc[rows])<=set(predictions.cell_id):raise ValueError('Missing predictions for evaluation cells')
    scores=predictions.set_index('cell_id').loc[data.cells.cell_id.iloc[rows],list(data.targets)].to_numpy()
    if not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any():raise ValueError('Invalid probabilities')
    records=[]
    for i,target in enumerate(data.targets):
        y=data.labels[rows,i];eligible=len(np.unique(y))==2
        records.append(dict(target=target,cells=len(y),positives=int(y.sum()),prevalence=float(y.mean()),
            AUPRC=float(average_precision_score(y,scores[:,i])) if y.sum()>0 else np.nan,
            AUROC=float(roc_auc_score(y,scores[:,i])) if eligible else np.nan,auroc_evaluable=eligible))
    return pd.DataFrame(records)
