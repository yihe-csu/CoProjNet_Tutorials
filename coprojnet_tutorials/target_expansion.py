"""Fixed-budget candidates from released scores; no fitting or reranking choices."""
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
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
