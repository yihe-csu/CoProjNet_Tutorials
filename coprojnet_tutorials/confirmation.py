"""Optional ACB-I confirmation from its separately frozen experiment."""
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from .target_expansion import shortlist,SEEDS

def acb_confirmation(pfc):
    folder=pfc['root']/'acb_confirmation'
    if not folder.is_dir():raise FileNotFoundError('Extract optional pack 07_acb_confirmation.zip before enabling this extension.')
    cells=pfc['cells'][['cell_id','slice']].rename(columns={'slice':'section_id'})
    # These are evaluation labels, never fitting inputs.
    lab=pd.read_parquet(pfc['root']/'hidden_bla/evaluation_only_spatial_labels.parquet',filters=[('target','==','ACB-I')]).set_index('cell_id').loc[cells.cell_id]
    assert lab.label_evaluable.all();y=lab.detected.to_numpy(int);rows=[]
    for method in ['neural','joint']:
        values=[]
        for seed in SEEDS:
            name=f'joint_coprojnet_seed_{seed}_OOF.parquet' if method=='joint' else f'reference_only_neural_seed_{seed}.parquet'
            a=pd.read_parquet(folder/name);assert a.cell_id.is_unique and a.target.eq('ACB-I').all() and set(a.cell_id)==set(cells.cell_id)
            values.append(a.set_index('cell_id').loc[cells.cell_id,'score'].to_numpy())
        scores=np.mean(values,axis=0);take=shortlist(cells,scores)
        aps=[average_precision_score(y[ix],scores[ix]) for ix in cells.groupby('section_id').groups.values()]
        rows.append(dict(target='ACB-I',method=method,candidates=int(take.sum()),detected_hits=int(y[take].sum()),mean_section_AP=float(np.mean(aps))))
    result=pd.DataFrame(rows)
    assert result.candidates.eq(3600).all() and result.set_index('method').detected_hits.to_dict()=={'neural':1263,'joint':1303}
    return result
