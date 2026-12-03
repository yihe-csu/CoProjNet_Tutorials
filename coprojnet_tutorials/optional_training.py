"""Optional single-fold RNA-only target training with sanitized spatial packets.

Never reads evaluation_only_spatial_labels or chooses a checkpoint using target
spatial truth. A capped smoke run is marked explicitly and is not a result.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np,pandas as pd,torch
from scipy import sparse
from .adapters import RNAPath,JointPath,masked_auxiliary_loss
from .data import digest


def prepare_hidden_inputs(pfc,kind='hidden_bla',reference='Adult2_Adult3'):
    root=pfc['root'];packetdir=root/kind/'training_packets'
    interface=json.loads(next(packetdir.glob('*interface.json')).read_text())
    packet=next(r for r in interface['folds'] if r['fold_id']==1)
    target='BLA-I' if kind=='hidden_bla' else 'ENTl-I';aux=packet['auxiliary_targets']
    if target in aux:raise ValueError('Hidden target leaked into auxiliary target list')
    paths={}
    for name in ['labels','train_cells','graph']:
        path=packetdir/Path(packet[name]['path']).name
        if digest(path)!=packet[name]['sha256']:raise ValueError('Sanitized packet hash mismatch: '+name)
        paths[name]=path
    train=pd.read_parquet(paths['train_cells']);rows=pd.read_parquet(paths['labels'])
    if set(rows.target)!=set(aux) or target in set(rows.target):raise ValueError('Auxiliary labels contain the hidden target')
    if not set(rows.slice_id).issubset(packet['train_sections']):raise ValueError('Non-training sections in auxiliary packet')
    spatial=pd.read_parquet(root/'reference_inputs/spatial_cells.parquet').sort_values('matrix_row')
    assert spatial.iloc[train.matrix_row].cell_id.tolist()==train.cell_id.tolist()
    source=pd.read_parquet(root/'reference_inputs/source_cells.parquet').sort_values('matrix_row')
    labels=pd.read_parquet(root/'reference_inputs/source_all_target_labels.parquet',filters=[('target','==',target)]).set_index('cell_id').loc[source.cell_id]
    keep=labels.label_evaluable.to_numpy(bool)
    if kind=='entl':
        animals={'Adult2_Adult3':['Adult2','Adult3'],'Adult2_only':['Adult2'],'Adult3_only':['Adult3']}[reference]
        keep &= source.animal_id.isin(animals).to_numpy()
    sx=sparse.load_npz(root/'reference_inputs/source_detection.npz')[source.matrix_row.to_numpy()[keep]].toarray().astype(np.float32)
    sy=labels.detected.to_numpy(dtype=np.float32,na_value=np.nan)[keep,None]
    assert np.isfinite(sy).all()
    ai=train.matrix_row.to_numpy();ax=sparse.load_npz(root/'reference_inputs/spatial_detection.npz')[ai].toarray().astype(np.float32)
    coord=spatial.iloc[ai][['ML_new','DV_new','AP_new']].to_numpy(np.float64)
    z=((coord-np.array(packet['coordinate_mean']))/np.array(packet['coordinate_scale'])).astype(np.float32)
    mask=rows.pivot(index='cell_id',columns='target',values='label_evaluable').reindex(index=train.cell_id,columns=aux).to_numpy(bool)
    y=rows.pivot(index='cell_id',columns='target',values='detected').reindex(index=train.cell_id,columns=aux).to_numpy(np.float32,na_value=np.nan)
    y=np.where(mask,y,0);assert np.isfinite(y).all()
    return dict(sx=sx,sy=sy,ax=ax,z=z,y=y,mask=mask,graph=np.load(paths['graph'])['gcn_adjacency'],packet=packet,target=target,source_ids=source.cell_id.to_numpy()[keep])


def fit_hidden_task(pfc,out,kind='hidden_bla',seed=42,reference='Adult2_Adult3',max_updates=None):
    """Train a reference/Joint pair, fold1; full inherited budget unless smoke-capped."""
    from src.train import set_global_seed
    from src.losses import AsymmetricLoss
    a=prepare_hidden_inputs(pfc,kind,reference);device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dest=Path(out)/f'{kind}_{reference}_seed{seed}'
    if max_updates is not None:dest=dest.with_name(dest.name+'_SMOKE')
    if dest.exists():raise FileExistsError('Choose a new optional output directory: '+str(dest))
    dest.mkdir(parents=True)
    audit={}
    for method in ['reference','joint']:
        set_global_seed(seed);model=JointPath(seed,a['graph']) if method=='joint' else RNAPath(seed);model.to(device)
        optim=torch.optim.Adam(model.parameters(),lr=.0005);loss=AsymmetricLoss(gamma_neg=2.)
        tensors={k:torch.from_numpy(a[k]).to(device) for k in ['sx','sy','ax','z','y','mask']}
        rs=np.random.default_rng(seed+2000);ra=np.random.default_rng(seed+3000);updates=0;start=time.perf_counter();history=[];order_hash=hashlib.sha256()
        for epoch in range(50):
            order=rs.permutation(len(a['sx']));order_hash.update(order.astype('<i8').tobytes());terms=[]
            model.train()
            for i in range(0,len(order),256):
                ix=order[i:i+256];optim.zero_grad(set_to_none=True);torch.manual_seed(seed+100000+updates)
                if device.type=='cuda':torch.cuda.manual_seed_all(seed+100000+updates)
                source_term=loss(model.target_logits(tensors['sx'][ix]) if method=='joint' else model(tensors['sx'][ix]),tensors['sy'][ix]);total=source_term
                if method=='joint':
                    ai=ra.integers(0,len(a['ax']),size=256)
                    total=total+masked_auxiliary_loss(model.auxiliary_logits(tensors['ax'][ai],tensors['z'][ai]),tensors['y'][ai],tensors['mask'][ai])
                assert torch.isfinite(total);total.backward();optim.step();updates+=1;terms.append(float(total.detach()))
                if max_updates is not None and updates>=max_updates:break
            history.append(dict(epoch=epoch+1,loss=float(np.mean(terms)),updates=updates))
            if epoch==0 or (epoch+1)%10==0:print(method,'epoch',epoch+1,'updates',updates,flush=True)
            if max_updates is not None and updates>=max_updates:break
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        path=dest/f'{method}.pt';torch.save(dict(format='tutorial_optional_target_v1',state=state,kind=kind,reference=reference,seed=seed,fold=1,smoke=max_updates is not None),path)
        restored=JointPath(seed,a['graph']) if method=='joint' else RNAPath(seed);restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['state']);restored.eval();model.eval()
        with torch.inference_mode():
            q=tensors['sx'][:32];x=(model.rna if method=='joint' else model)(q).cpu().numpy();v=(restored.rna if method=='joint' else restored)(q.cpu()).numpy()
        np.testing.assert_allclose(x,v,atol=2e-6,rtol=2e-5)
        audit[method]=dict(updates=updates,seconds=time.perf_counter()-start,source_order_sha=order_hash.hexdigest(),checkpoint_sha=digest(path),replay=True)
        pd.DataFrame(history).to_csv(dest/f'{method}_history.csv',index=False)
        del model,restored,optim,tensors
        if torch.cuda.is_available():torch.cuda.empty_cache()
    assert audit['reference']['updates']==audit['joint']['updates'] and audit['reference']['source_order_sha']==audit['joint']['source_order_sha']
    result=dict(kind=kind,reference=reference,seed=seed,fold=1,source_cells=len(a['sx']),auxiliary_targets=len(a['graph']),hidden_target=a['target'],spatial_hidden_labels_read=False,selection='final fixed-budget checkpoint',smoke=max_updates is not None,models=audit)
    (dest/'audit.json').write_text(json.dumps(result,indent=2));return result
