"""Model adapters, checkpoint replay verification, and bounded tutorial training."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import hashlib
import inspect
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn import functional as F
from .core import file_sha256 as digest
from .benchmark import training_data, standardize, prediction, rows_for, score_frame


# --- Frozen experiment model adapters ---
ARMS=("Gene-only","Spatial-only")
class SingleModality(nn.Module):
    def __init__(self, full, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"未知消融 {arm}")
        self.arm = arm
        self.input_dim = full.input_dim if arm == "Gene-only" else 0
        self.coordinate_dim = full.coordinate_dim if arm == "Spatial-only" else 0
        self.target_encoder = full.target_encoder
        self.cross_attention = full.cross_attention
        self.readout = full.readout
        self.target_bias = full.target_bias
        self.register_buffer("adjacency", full.adjacency)
        self.register_buffer("target_features", full.target_features)
        if arm == "Gene-only":
            self.gene_encoder = full.gene_encoder
        else:
            self.coordinate_encoder = full.coordinate_encoder
            self.query_conditioner = full.query_conditioner
            self.target_projection = full.target_projection
            self.spatial_projection = full.spatial_projection
            self.interaction_output = full.interaction_output
            old_input, activation, output = full.gate_network
            # 去掉表达列，保留 Full 原始坐标列的初始参数。
            with torch.random.fork_rng(devices=[]):
                coord_input = nn.Linear(full.coordinate_dim, old_input.out_features)
            with torch.no_grad():
                coord_input.weight.copy_(old_input.weight[:, -full.coordinate_dim:])
                coord_input.bias.copy_(old_input.bias)
            self.gate_network = nn.Sequential(coord_input, activation, output)

    def forward(self, expression, coordinates):
        if (expression.ndim != 2 or coordinates.ndim != 2
                or expression.shape != (len(coordinates), self.input_dim)
                or coordinates.shape[1] != self.coordinate_dim):
            raise ValueError("输入不符合该消融的维度，禁用模态必须为零列")
        targets = self.target_encoder(self.target_features, self.adjacency)
        if self.arm == "Gene-only":
            tokens = self.gene_encoder(expression)
            query = targets[None].expand(len(expression), -1, -1)
        else:
            tokens = self.coordinate_encoder(coordinates)
            hidden = self.query_conditioner[1](self.query_conditioner[0](coordinates))
            shared = self.query_conditioner[2](hidden)
            interaction = self.target_projection(targets)[None] * self.spatial_projection(hidden)[:, None]
            shift = self.interaction_output(interaction)
            gate = 2 * torch.sigmoid(self.gate_network(coordinates[:, None]))
            query = targets[None] + shared[:, None] + gate * shift
        return self.readout(self.cross_attention(query, tokens, tokens)).squeeze(-1) + self.target_bias

class StaticQueryCoProjNet(nn.Module):
    def __init__(self, adjacency, **config):
        super().__init__()
        from src.model import CoProjNet
        full = CoProjNet(adjacency, **config)
        self.input_dim, self.coordinate_dim = full.input_dim, full.coordinate_dim
        self.gene_encoder = full.gene_encoder
        self.coordinate_encoder = full.coordinate_encoder
        self.target_encoder = full.target_encoder
        self.cross_attention = full.cross_attention
        self.readout = full.readout
        self.target_bias = full.target_bias
        self.register_buffer("adjacency", full.adjacency)
        self.register_buffer("target_features", full.target_features)
        self._model_configuration = {**full.get_config(), "model_class": "query_models.StaticQueryCoProjNet",
                                     "query_mode": "static"}

    def get_config(self):
        return deepcopy(self._model_configuration)

    def _attention_inputs(self, expression, coordinates):
        from src.model import CoProjNet
        CoProjNet._check_inputs(self, expression, coordinates)
        targets = self.target_encoder(self.target_features, self.adjacency)
        query = targets[None].expand(len(expression), -1, -1)
        tokens = torch.cat((self.gene_encoder(expression), self.coordinate_encoder(coordinates)), dim=1)
        return query, tokens, tokens

    def forward(self, expression, coordinates):
        from src.model import CoProjNet
        return CoProjNet.forward(self, expression, coordinates)

class RNAPath(nn.Module):
    """Explicit RNA-only path built from existing CoProjNet components."""
    def __init__(self,seed):
        super().__init__()
        from src.model import GeneValueTokenizer, TargetGeneAttention
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.gene_encoder=GeneValueTokenizer(32,64)
            self.attention=TargetGeneAttention(64,2,128,.4)
            self.query=nn.Parameter(torch.empty(1,64));nn.init.normal_(self.query,std=.02)
            self.readout=nn.Linear(64,1,bias=False)
            self.bias=nn.Parameter(torch.zeros(1))
    def forward(self,expression):
        tokens=self.gene_encoder(expression)
        q=self.query[None].expand(len(expression),-1,-1)
        representation=self.attention(q,tokens,tokens)
        return self.readout(representation).squeeze(-1)+self.bias

class JointPath(nn.Module):
    def __init__(self,seed,adjacency):
        super().__init__()
        from src.model import build_coprojnet
        self.rna=RNAPath(seed)
        self.aux=build_coprojnet(adjacency,seed=seed+9000,input_dim=32,coordinate_dim=3,num_targets=len(adjacency),
            hidden_dim=64,num_heads=2,ffn_dim=128,dropout=.4,query_hidden_dim=32,interaction_rank=8,gate_hidden_dim=16,
            spatial_wavelength=4.,spatial_hidden_dim=41,spatial_dropout=.4)
        self.aux.gene_encoder=self.rna.gene_encoder
        self.aux.cross_attention=self.rna.attention
    def target_logits(self,expression):return self.rna(expression)
    def auxiliary_logits(self,expression,coordinates):return self.aux(expression,coordinates)

def masked_auxiliary_loss(logits,labels,mask):
    from src.losses import CoProjNetLoss
    if bool(mask.all()):return CoProjNetLoss(gamma_neg=2.,ranking_weight=.05)(logits,labels)
    mask=mask.bool();safe=torch.where(mask,labels,torch.zeros_like(labels))
    if not bool(mask.any()):return logits.sum()*0
    term=safe*F.softplus(-logits)+(1-safe)*torch.sigmoid(logits).pow(2.)*F.softplus(logits)
    asl=term.masked_select(mask).mean()
    positives=mask&safe.bool();negatives=mask&~safe.bool()
    pairs=positives[:,:,None]&negatives[:,None,:]
    ranking=F.softplus(logits[:,None,:]-logits[:,:,None]).masked_fill(~pairs,0.).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
    return asl+.05*ranking.mean()


# --- Trusted released checkpoint replay ---
def replay_main(pfc,method='Full',fold=1,seed=42,limit=512):
    from src.model import CoProjNet,load_coprojnet_checkpoint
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


# --- Main and ablation fold training ---
def run_contract(pfc,fold,seed,arm,training):
    """Bind reuse to every numerical input, objective, split and implementation."""
    import src.model,src.graph,src.losses,src.train
    from . import benchmark,modeling,core
    cfg=json.loads((pfc['root']/'common/formal_config.json').read_text())
    assets=['X_expression_csr.npz','X_spatial.npy','target_labels.npy','expression_features.csv','target_schema.csv','split_assignments.parquet','metadata.parquet']
    modules=[src.model,src.graph,src.losses,src.train,benchmark,modeling,core]
    contract=dict(version=2,fold=fold,seed=seed,arm=arm,training=training,loss=cfg['loss'],graph=cfg['graph'],model=cfg['model'],
        inputs={name:digest(pfc['root']/'common'/name) for name in assets},
        code={module.__name__:digest(inspect.getfile(module)) for module in modules},
        initialization='set_global_seed(seed); direct CoProjNet constructor',wrapper_contract='tutorial-training-v2',torch_version=torch.__version__,numpy_version=np.__version__)
    return contract,hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()


def infer(model,x,z,device='cpu',batch=256,arm='Full'):
    model.to(device).eval();values=[]
    with torch.inference_mode():
        for start in range(0,len(x),batch):
            a=torch.as_tensor(x[start:start+batch],device=device)
            b=torch.as_tensor(z[start:start+batch],device=device)
            if arm=='Gene-only':b=b[:,:0]
            if arm=='Spatial-only':a=a[:,:0]
            values.append(model(a,b).sigmoid().cpu().numpy())
    return np.concatenate(values)


def train_one_fold(pfc,out,fold=0,seed=42,arm='Full',device=None,max_epochs=None):
    """Actual fitting; completed tutorial fits may be replayed without overwriting."""
    from src.model import CoProjNet
    from src.graph import GraphBuildConfig,build_coprojection_graph
    from src.losses import CoProjNetLoss
    from src.data import make_dataloaders
    from src.train import TrainingConfig,set_global_seed,fit_model,save_training_artifacts
    torch.set_num_threads(int(os.environ.get('COPROJNET_CPU_THREADS','4')))
    cfg=json.loads((pfc['root']/'common/formal_config.json').read_text())
    tc=TrainingConfig(**cfg['training'],seed=seed)
    if max_epochs is not None:tc=TrainingConfig(**{**asdict(tc),'max_epochs':max_epochs})
    td=training_data(pfc,fold)
    graph=build_coprojection_graph(td.y_train,GraphBuildConfig(**cfg['graph']))
    signature,key=run_contract(pfc,fold,seed,arm,asdict(tc))
    dest=Path(out)/f'{arm}_fold{fold}_seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    statefile=dest/'tutorial_model.pt';done=dest/'complete.json'
    set_global_seed(seed)
    model=StaticQueryCoProjNet(graph.gcn_adjacency,**cfg['model']) if arm=='Static' else CoProjNet(graph.gcn_adjacency,**cfg['model'])
    if arm in ['Gene-only','Spatial-only']:model=SingleModality(model,arm)
    device=device or os.environ.get('COPROJNET_TRAIN_DEVICE') or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    if done.exists():
        record=json.loads(done.read_text());assert record['signature']==key,'Inputs/code/config changed or legacy cache: choose a new output directory; no silent cache migration.'
        assert record['checkpoint_sha256']==digest(statefile),'Cached model changed'
        model.load_state_dict(torch.load(statefile,map_location='cpu',weights_only=False)['state'],strict=True)
        print('Replaying previously completed TUTORIAL fit (not a historical manuscript model):',dest.name)
    else:
        a,b=make_dataloaders(td,tc.batch_size,seed,pin_memory=device.startswith('cuda'))
        if arm in ['Gene-only','Spatial-only']:
            from dataclasses import replace
            td=replace(td,x_train=td.x_train if arm=='Gene-only' else td.x_train[:,:0],x_validation=td.x_validation if arm=='Gene-only' else td.x_validation[:,:0],coordinates_train=td.coordinates_train if arm=='Spatial-only' else td.coordinates_train[:,:0],coordinates_validation=td.coordinates_validation if arm=='Spatial-only' else td.coordinates_validation[:,:0])
            a,b=make_dataloaders(td,tc.batch_size,seed,pin_memory=device.startswith('cuda'))
        print('Fitting',arm,'fold',fold,'seed',seed,'on',device,flush=True)
        live=[]
        def progress(r,best):
            live.append(asdict(r));pd.DataFrame(live).to_csv(dest/'history_live.csv',index=False)
            if r.epoch==1 or r.epoch%5==0:print(f'epoch {r.epoch}: validation macro-AP {r.validation_macro_auprc:.5f}; best epoch {best}; epoch seconds {r.elapsed_seconds:.2f}',flush=True)
        if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
        result=fit_model(model,a,b,target_names=pfc['targets'],config=tc,device=device,criterion=CoProjNetLoss(**cfg['loss']),epoch_callback=progress)
        pd.DataFrame([asdict(v) for v in result.history]).to_csv(dest/'history.csv',index=False)
        torch.save(dict(state=result.best_state_dict,signature=signature),statefile)
        if arm=='Full':save_training_artifacts(result,dest/'portable_checkpoint',model_config=model.get_config(),training_config=tc,data=td,run_id=f'tutorial_fold{fold}_seed{seed}',device=device)
        record=dict(signature=key,configuration=signature,best_epoch=result.best_epoch,elapsed_seconds=result.elapsed_seconds,
           validation_macro_ap=result.best_validation_macro_auprc,checkpoint_sha256=digest(statefile),
           peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device.startswith('cuda') else 0,
           parameter_count=sum(v.numel() for v in model.parameters()),actual_training=True,device=device,cpu_threads=torch.get_num_threads())
        done.write_text(json.dumps(record,indent=2))
    # Checkpoint reload and prediction replay are performed on every execution.
    model.load_state_dict(torch.load(statefile,map_location='cpu',weights_only=False)['state'],strict=True)
    original_td=training_data(pfc,fold)
    ix=original_td.test_row_indices
    x,z=standardize(pfc['x'][ix].toarray(),pfc['z'][ix],original_td.expression_standardization.mean,original_td.expression_standardization.std,original_td.coordinate_standardization.mean,original_td.coordinate_standardization.std)
    score=infer(model,x,z,device,arm=arm)
    pred=dest/'test_predictions.npz'
    if pred.exists():np.testing.assert_allclose(score,np.load(pred)['y_prob'],rtol=1e-5,atol=1e-6)
    else:np.savez_compressed(pred,row_index=ix,y_prob=score)
    model.cpu()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return record,score,ix


def train_xgboost(pfc,out,fold=0,seed=42):
    import xgboost as xgb
    td=training_data(pfc,fold);cfg=json.loads((pfc['root']/'common/formal_config.json').read_text())['xgb']
    contract,key=run_contract(pfc,fold,seed,'XGBoost',cfg)
    contract['xgboost_version']=xgb.__version__;key=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    dest=Path(out)/f'XGBoost_fold{fold}_seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    complete=dest/'complete.json';cached=None
    if complete.exists():
        cached=json.loads(complete.read_text());assert cached['signature']==key,'XGBoost input/config/implementation mismatch: use a new run directory'
        for rec in cached['models']:assert digest(dest/rec['filename'])==rec['sha256'],'XGBoost model hash mismatch'
    elif list(dest.glob('target_*.ubj')):raise RuntimeError('Incomplete or legacy XGBoost cache; choose a new output directory.')
    xtr=np.concatenate([td.x_train,td.coordinates_train],1);xval=np.concatenate([td.x_validation,td.coordinates_validation],1)
    x,z=standardize(pfc['x'][td.test_row_indices].toarray(),pfc['z'][td.test_row_indices],td.expression_standardization.mean,td.expression_standardization.std,td.coordinate_standardization.mean,td.coordinate_standardization.std)
    xtest=np.concatenate([x,z],1);scores=[];records=[]
    for j,target in enumerate(pfc['targets']):
        path=dest/f'target_{j:02d}.ubj';dm=xgb.DMatrix(xtest)
        if path.exists():model=xgb.Booster();model.load_model(path)
        else:
            tr=xgb.DMatrix(xtr,label=td.y_train[:,j]);va=xgb.DMatrix(xval,label=td.y_validation[:,j])
            def metric(pred,dm):return 'AP',float(average_precision_score(dm.get_label(),pred))
            callback=xgb.callback.EarlyStopping(rounds=cfg['early_stopping_rounds'],metric_name='AP',data_name='validation',maximize=True,save_best=True,min_delta=cfg['min_delta'])
            model=xgb.train(dict(cfg['params'],seed=seed),tr,num_boost_round=cfg['num_boost_round'],evals=[(va,'validation')],custom_metric=metric,callbacks=[callback],verbose_eval=False)
            model.save_model(path)
        scores.append(model.predict(dm));records.append(dict(target=target,filename=path.name,best_iteration=model.best_iteration,sha256=digest(path)))
        print('XGBoost',target,'best iteration',model.best_iteration,flush=True)
    score=np.stack(scores,1);predfile=dest/'test_predictions.npz'
    if predfile.exists():
        with np.load(predfile) as z:
            np.testing.assert_array_equal(td.test_row_indices,z['row_index']);np.testing.assert_array_equal(score,z['y_prob'])
    else:np.savez_compressed(predfile,row_index=td.test_row_indices,y_prob=score)
    if not complete.exists():
        pd.DataFrame(records).to_csv(dest/'models.csv',index=False)
        complete.write_text(json.dumps(dict(signature=key,configuration=contract,models=records,prediction_sha256=digest(predfile),actual_training=True),indent=2))
    else:assert digest(predfile)==cached['prediction_sha256']
    return score,td.test_row_indices


# --- Optional hidden/unmeasured target training ---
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
