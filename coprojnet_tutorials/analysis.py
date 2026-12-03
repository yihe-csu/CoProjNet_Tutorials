"""Explicit metric estimands and identity-preserving analyses."""
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score
from .data import prediction,rows_for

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
