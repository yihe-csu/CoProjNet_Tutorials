"""Trusted released checkpoints only. Never load an untrusted pickle checkpoint."""
import json
import numpy as np,torch
from .data import standardize,prediction,rows_for
from .training import infer

def replay_main(pfc,method='Full',fold=1,seed=42,limit=512):
    from src.model import CoProjNet,load_coprojnet_checkpoint
    from .adapters import SingleModality,StaticQueryCoProjNet
    path=pfc['root']/'models'/f'{method}_fold{fold}_seed{seed}.pt'
    if method=='Full':model,payload=load_coprojnet_checkpoint(path)
    else:
        payload=torch.load(path,map_location='cpu',weights_only=False)
        state=payload['state_dict'] if 'state_dict' in payload else payload['state']
        cfg=json.loads((pfc['root']/'common/formal_config.json').read_text())['model']
        model=StaticQueryCoProjNet(state['adjacency'],**cfg) if method=='Static' else SingleModality(CoProjNet(state['adjacency'],**cfg),method)
        model.load_state_dict(state,strict=True)
    ix=rows_for(pfc,fold,'test')[:limit]
    with np.load(pfc['root']/'common'/f'scaler_fold{fold}.npz') as s:
        x,z=standardize(pfc['x'][ix].toarray(),pfc['z'][ix],s['expression_mean'],s['expression_std'],s['coordinate_mean'],s['coordinate_std'])
    score=infer(model,x,z,arm=method)
    expected=prediction(pfc,method,seed)[ix]
    np.testing.assert_allclose(score,expected,rtol=2e-5,atol=2e-6)
    return dict(method=method,fold=fold,seed=seed,replayed_cells=len(ix),max_error=float(abs(score-expected).max()),parameters=sum(v.numel() for v in model.parameters()))


def replay_hidden(pfc,kind='hidden_bla',method='joint',reference='Adult2_Adult3',fold=1,seed=42,limit=512):
    from scipy import sparse
    import pandas as pd
    from .adapters import RNAPath,JointPath
    from .target_expansion import score_frame
    base=pfc['root']/kind
    folder=base/'models'/(reference if kind=='entl' else '')
    name=f'joint_fold_{fold}_seed_{seed}' if method=='joint' else f'reference_seed_{seed}'
    payload=torch.load(folder/name/'checkpoint.pt',map_location='cpu',weights_only=False)
    state=payload['model_state']
    model=JointPath(seed,state['aux.adjacency']) if method=='joint' else RNAPath(seed)
    model.load_state_dict(state,strict=True);model.eval()
    cells=pd.read_parquet(pfc['root']/'reference_inputs/spatial_cells.parquet')
    frame=score_frame(pfc,kind,method,reference,seed)
    wanted=frame.loc[frame.outer_fold.eq(fold),'cell_id'].sort_values().iloc[:limit]
    sub=cells.set_index('cell_id').loc[wanted]
    x=sparse.load_npz(pfc['root']/'reference_inputs/spatial_detection.npz')[sub.matrix_row].toarray().astype(np.float32)
    # The hidden target head reads RNA only. Coordinates cannot enter this call.
    rna=model.rna if method=='joint' else model
    with torch.inference_mode():actual=rna(torch.from_numpy(x)).sigmoid().numpy().ravel()
    expected=frame.set_index('cell_id').loc[wanted,'score'].to_numpy()
    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-6)
    return dict(task=kind,method=method,reference=reference,cells=len(wanted),auxiliary_targets=len(state['aux.adjacency']) if method=='joint' else 0,max_error=float(abs(actual-expected).max()),input='32 detection features; RNA-only target head')
