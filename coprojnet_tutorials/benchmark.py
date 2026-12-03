"""Benchmark dataset loading, evaluation metrics, spatial slicing, and unmeasured-target consensus."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from .core import (
    resolve_project,
    standardization_statistics,
    standardize_pair as standardize,
    file_sha256 as digest,
)


# --- Dataset loading and fold preprocessing ---
def setup(project_root=None):
    return resolve_project(project_root,require_common=True)


def load_pfc(data_dir):
    p=Path(data_dir)/'common'
    x=sparse.load_npz(p/'X_expression_csr.npz').astype(np.float32)
    z=np.load(p/'X_spatial.npy');y=np.load(p/'target_labels.npy')
    cells=pd.read_parquet(p/'metadata.parquet').sort_values('row_index').reset_index(drop=True)
    genes=pd.read_csv(p/'expression_features.csv').sort_values('feature_index').feature_name.tolist()
    targets=pd.read_csv(p/'target_schema.csv').sort_values('target_index').target_name.tolist()
    roles=pd.read_parquet(p/'split_assignments.parquet')
    assert x.shape==(len(cells),len(genes)) and y.shape==(len(cells),len(targets)) and z.shape==(len(cells),3)
    assert cells.cell_id.is_unique and np.array_equal(cells.row_index,np.arange(len(cells)))
    return dict(root=Path(data_dir),x=x,z=z,y=y,cells=cells,genes=genes,targets=targets,roles=roles)

def rows_for(pfc,fold,split):
    d=pfc['roles'];return np.sort(d.loc[d.fold_id.eq(fold)&d.split.eq(split),'row_index'].to_numpy(dtype=np.int64))

def training_data(pfc,fold=0):
    from src.data import TrainingData,StandardizationStats
    roles={s:rows_for(pfc,fold,s) for s in ['train','validation','test']}
    assert all(set(roles[a]).isdisjoint(roles[b]) for a,b in [('train','validation'),('train','test'),('validation','test')])
    x=pfc['x'][roles['train']].toarray();z=pfc['z'][roles['train']].astype(np.float64)
    def stats(v,names):
        m,s=standardization_statistics(v)
        return StandardizationStats(m,s,tuple(names))
    xs=stats(x,pfc['genes']);zs=stats(z,['ML_new','DV_new','AP_new'])
    def scaled(rows):return standardize(pfc['x'][rows].toarray(),pfc['z'][rows],xs.mean,xs.std,zs.mean,zs.std)
    a,b=scaled(roles['train']);c,d=scaled(roles['validation'])
    return TrainingData(a,b,pfc['y'][roles['train']],roles['train'],c,d,pfc['y'][roles['validation']],roles['validation'],roles['test'],tuple(pfc['genes']),tuple(pfc['targets']),('ML_new','DV_new','AP_new'),xs,zs,dict(bundle_dir=str(pfc['root']/'common'),fold=fold))


def prediction(pfc,method='Full',seed=42):
    with np.load(pfc['root']/'predictions'/f'{method}_seed_{seed}.npz',allow_pickle=False) as f:
        rows=f['row_index'];scores=f['y_prob'];fold=f['outer_fold']
    assert len(rows)==len(pfc['cells']) and np.array_equal(rows,np.arange(len(rows)))
    assert scores.shape==pfc['y'].shape and np.isfinite(scores).all()
    for k in range(5):assert np.array_equal(np.flatnonzero(fold==k),rows_for(pfc,k,'test'))
    return scores


# --- Evaluation metrics and multi-fold benchmark ---
def metrics(y,p):
    assert y.shape==p.shape and np.isfinite(p).all()
    ok=(y.sum(0)>0)&(y.sum(0)<len(y));assert ok.all(),'Undefined target metric; do not silently remove it'
    b=p>=.5
    return dict(macro_ap=average_precision_score(y,p,average='macro'),macro_auc=roc_auc_score(y,p,average='macro'),
        micro_ap=average_precision_score(y,p,average='micro'),micro_auc=roc_auc_score(y,p,average='micro'),
        precision=precision_score(y,b,average='micro',zero_division=0),recall=recall_score(y,b,average='micro',zero_division=0),f1=f1_score(y,b,average='micro',zero_division=0))

def full_benchmark(pfc,methods=('Full','XGBoost')):
    rows=[];targets=[]
    for method in methods:
        for seed in [42,43,44]:
            p=prediction(pfc,method,seed)
            for fold in range(5):
                ix=rows_for(pfc,fold,'test');rows.append(dict(method=method,seed=seed,fold=fold,**metrics(pfc['y'][ix],p[ix])))
            for j,t in enumerate(pfc['targets']):targets.append(dict(method=method,seed=seed,target=t,AP=average_precision_score(pfc['y'][:,j],p[:,j]),AUROC=roc_auc_score(pfc['y'][:,j],p[:,j]),prevalence=pfc['y'][:,j].mean()))
    frame=pd.DataFrame(rows);target=pd.DataFrame(targets)
    # First average training seeds within each fold, then give the five folds equal weight.
    summary=frame.groupby(['method','fold']).mean(numeric_only=True).groupby('method').mean(numeric_only=True).drop(columns=['seed'])
    return frame,target,summary


# --- Section-level spatial slice helper ---
def slice_data(pfc,section='IT_slice_11'):
    ix=np.flatnonzero(pfc['cells'].slice.eq(section))
    assert len(ix)==5659 if section=='IT_slice_11' else len(ix)>0
    fold=next(k for k in range(5) if set(ix).issubset(set(rows_for(pfc,k,'test'))))
    p=np.mean([prediction(pfc,'Full',s)[ix] for s in [42,43,44]],axis=0)
    frame=pfc['cells'].iloc[ix].copy();frame['outer_fold']=fold
    return frame,p,pfc['y'][ix]


# --- Unmeasured-target screening and cross-reference consensus ---
REFS=('Adult2_Adult3','Adult2_only','Adult3_only')
SEEDS=(42,43,44)
REGIONS=('MOs','ACAd','ACAv','PL','ILA','DP','ORBm')

def score_frame(pfc,kind,method,reference='Adult2_Adult3',seed=42):
    if kind=='hidden_bla':name=f'joint_coprojnet_seed_{seed}_OOF.parquet' if method=='joint' else f'reference_only_neural_seed_{seed}.parquet'
    else:name=f'{reference}_{method}_seed_{seed}'+('_OOF.parquet' if method=='joint' else '.parquet')
    a=pd.read_parquet(pfc['root']/kind/'scores'/name)
    assert a.cell_id.is_unique and set(a.cell_id)==set(pfc['cells'].cell_id)
    return a.set_index('cell_id').loc[pfc['cells'].cell_id].reset_index()

def shortlist(cells,scores,k=100):
    if not cells.cell_id.is_unique or len(cells)!=len(scores) or not np.isfinite(scores).all():raise ValueError('Invalid candidate identities/scores')
    a=pd.DataFrame(dict(row=np.arange(len(cells)),section=cells.section_id.to_numpy(),cell_id=cells.cell_id.to_numpy(),score=scores))
    counts=a.groupby('section').size()
    if (counts<k).any():raise ValueError('Candidate budget exceeds section size')
    b=a.sort_values(['section','score','cell_id'],ascending=[True,False,True],kind='mergesort').groupby('section',sort=False).head(k)
    selected=np.zeros(len(cells),bool);selected[b.row]=True
    return selected

def hidden_benchmark(pfc):
    cells=pfc['cells'][['cell_id','slice']].rename(columns={'slice':'section_id'}).copy()
    # Evaluation labels are opened only after predictions have been frozen.
    lab=pd.read_parquet(pfc['root']/'hidden_bla/evaluation_only_spatial_labels.parquet',filters=[('target','==','BLA-I')]).set_index('cell_id').loc[cells.cell_id]
    assert lab.label_evaluable.all();truth=lab.detected.to_numpy(dtype=int)
    rows=[];pred={}
    for method in ['neural','joint']:
        scores=np.mean([score_frame(pfc,'hidden_bla','reference' if method=='neural' else 'joint',seed=s).score.to_numpy() for s in SEEDS],axis=0)
        take=shortlist(cells,scores);aps=[]
        for section,idx in cells.groupby('section_id').groups.items():aps.append(average_precision_score(truth[idx],scores[idx]))
        rows.append(dict(method=method,candidates=int(take.sum()),detected_hits=int(truth[take].sum()),mean_section_AP=np.mean(aps)))
        pred[method]=dict(score=scores,selected=take)
    cells['detected']=truth
    return pd.DataFrame(rows),cells,pred

def consensus(pfc):
    cells=pd.read_parquet(pfc['root']/'reference_inputs/spatial_cells.parquet').sort_values('matrix_row').reset_index(drop=True).rename(columns={'slice_id':'section_id'})
    assert cells.cell_id.tolist()==pfc['cells'].cell_id.tolist()
    result={};regional=[];summary=[]
    for method in ['joint','reference']:
        score={};sel={}
        for ref in REFS:
            for seed in SEEDS:
                score[ref,seed]=score_frame(pfc,'entl',method,ref,seed).score.to_numpy()
                sel[ref,seed]=shortlist(cells,score[ref,seed])
            score[ref,'mean']=np.mean([score[ref,s] for s in SEEDS],axis=0)
            sel[ref,'mean']=shortlist(cells,score[ref,'mean'])
        pooled=sel[REFS[0],'mean'];a=sel[REFS[1],'mean'];b=sel[REFS[2],'mean']
        pooled_votes=sum(sel[REFS[0],s].astype(int) for s in SEEDS)
        paired_votes=sum((sel[REFS[1],s]&sel[REFS[2],s]).astype(int) for s in SEEDS)
        informative=np.zeros(len(cells),bool)
        for section,idx in cells.groupby('section_id').groups.items():informative[idx]=all(np.ptp(score[ref,'mean'][idx])>0 for ref in REFS)
        strict=pooled&a&b&(pooled_votes>=2)&(paired_votes>=2)&informative
        out=cells.copy();out['pooled']=pooled;out['strict']=strict;out['pooled_seed_votes']=pooled_votes;out['paired_seed_votes']=paired_votes
        for ref in REFS:out[f'selected_{ref}']=sel[ref,'mean'];out[f'score_{ref}']=score[ref,'mean']
        expected=pd.read_parquet(pfc['root']/'entl'/f'reference_consensus_{"joint" if method=="joint" else "neural"}.parquet').set_index('cell_id').loc[out.cell_id]
        np.testing.assert_array_equal(strict,expected.strict_main_consensus)
        result[method]=out
        summary.append(dict(method=method,pooled=int(pooled.sum()),strict=int(strict.sum()),other=int((pooled&~strict).sum()),fraction=float(strict.sum()/pooled.sum())))
        for region in REGIONS:
            here=cells.subregion.eq(region).to_numpy();n=here.sum()
            allocation={ref:(np.sum(sel[ref,'mean']&here)/3600)/(n/len(cells)) for ref in REFS}
            good_seeds=sum(all((np.sum(sel[ref,s]&here)/3600)/(n/len(cells))>1 for ref in REFS[1:]) for s in SEEDS)
            sections=cells.loc[here&strict,'section_id'].nunique()
            regional.append(dict(method=method,region=region,screenable=int(n),pooled=int((here&pooled).sum()),adult2=int((here&a).sum()),adult3=int((here&b).sum()),strict=int((here&strict).sum()),sections=sections,
               pooled_allocation=allocation[REFS[0]],adult2_allocation=allocation[REFS[1]],adult3_allocation=allocation[REFS[2]],priority=all(v>1 for v in allocation.values()) and sections>=3 and good_seeds>=2))
    return pd.DataFrame(summary),pd.DataFrame(regional),result
