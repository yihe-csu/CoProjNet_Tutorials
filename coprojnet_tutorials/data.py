"""Data identity and training-only preprocessing shared by the four tutorials."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from ._shared import resolve_project, standardization_statistics, standardize_pair as standardize, file_sha256 as digest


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

