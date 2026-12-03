"""Bounded, provenance-checked tutorial training; never writes into source runs."""
from pathlib import Path
from dataclasses import asdict
import json,time,hashlib,os
import numpy as np
import pandas as pd
import torch
import inspect
from sklearn.metrics import average_precision_score
from .data import training_data,standardize,digest


def run_contract(pfc,fold,seed,arm,training):
    """Bind reuse to every numerical input, objective, split and implementation."""
    import src.model,src.graph,src.losses,src.train
    from . import data,adapters,_shared
    cfg=json.loads((pfc['root']/'common/formal_config.json').read_text())
    assets=['X_expression_csr.npz','X_spatial.npy','target_labels.npy','expression_features.csv','target_schema.csv','split_assignments.parquet','metadata.parquet']
    modules=[src.model,src.graph,src.losses,src.train,data,adapters,_shared]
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
    from .adapters import SingleModality,StaticQueryCoProjNet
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
