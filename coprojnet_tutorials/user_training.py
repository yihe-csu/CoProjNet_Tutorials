"""Train a dimension-configurable supervised model on a user's labeled cohort."""
from dataclasses import asdict
from pathlib import Path
import hashlib,json,os
import numpy as np
import pandas as pd
from .user_data import validate_dataset,aligned_inputs,input_fingerprint
from ._shared import standardization_statistics,standardize_pair,file_sha256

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
