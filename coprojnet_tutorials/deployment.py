"""Checkpoint-bound input compatibility and frozen prediction on aligned data."""
from pathlib import Path
import json
from ._shared import file_sha256
import numpy as np
import pandas as pd
from .user_data import validate_dataset,aligned_inputs,input_fingerprint

def display_target(contract,requested=None):
    targets=contract['target_names']
    selected=requested or ('BLA-I' if 'BLA-I' in targets else targets[0])
    if selected not in targets:raise ValueError('Select a display target from the loaded model: '+', '.join(targets))
    return selected

def check_compatibility(data,contract):
    errors=[]
    try:validate_dataset(data)
    except (ValueError,TypeError) as e:errors.append(str(e))
    required=tuple(contract['feature_names']);coordinates=tuple(contract['coordinate_names'])
    missing=sorted(set(required)-set(data.genes));missing_z=sorted(set(coordinates)-set(data.coordinate_names))
    if missing:errors.append('Required genes were not measured')
    if missing_z:errors.append('Required coordinate axes are absent')
    profiles=(data.definition.get('expression')==contract.get('expression_definition') and data.definition.get('coordinates')==contract.get('coordinate_definition'))
    fingerprint=input_fingerprint(data,required,coordinates) if not errors else None
    source_match=fingerprint is not None and fingerprint in contract.get('verified_source_fingerprints',[])
    kind=contract.get('contract_kind','original_source')
    own_model=(kind=='user_supervised' and profiles and not contract.get('unresolved'))
    allowed=not errors and profiles and (source_match or own_model)
    return dict(structural_pass=not errors,errors=errors,missing_genes=missing,extra_genes=sorted(set(data.genes)-set(required)),
        missing_coordinates=missing_z,gene_indices=[data.genes.index(g) for g in required] if not missing else [],
        coordinate_indices=[data.coordinate_names.index(c) for c in coordinates] if not missing_z else [],
        definition_match=profiles,source_fingerprint_match=source_match,input_fingerprint=fingerprint,
        inference_allowed=bool(allowed),external_deployment_allowed=False,definition_compatible_user_model=bool(not errors and own_model),
        allowed_scope='verified_source_replay' if allowed and source_match else ('compatible_user_model' if allowed else 'requires_input_resolution'),
        unresolved=[] if own_model else contract.get('unresolved',[]))

def load_contract(path):
    contract=json.loads(Path(path).read_text(encoding='utf8'))
    for names in ['feature_names','coordinate_names','target_names']:
        values=contract[names]
        if not values or len(set(values))!=len(values) or not all(isinstance(v,str) and v.strip() for v in values):raise ValueError('Invalid contract schema: '+names)
    return contract

def load_pretrained(checkpoint,contract_path,device='cpu'):
    """Load only trusted, SHA-bound format2 weights and validated preprocessing."""
    from src.model import load_coprojnet_checkpoint
    contract=load_contract(contract_path);checkpoint=Path(checkpoint)
    if file_sha256(checkpoint)!=contract['checkpoint_sha256']:raise ValueError('Checkpoint does not match input contract')
    model,payload=load_coprojnet_checkpoint(checkpoint,device=device)
    for ck,key in [('feature_names','input_dim'),('coordinate_names','coordinate_dim'),('target_names','num_targets')]:
        if list(payload[ck])!=contract[ck] or payload['model_config'][key]!=len(contract[ck]):raise ValueError('Checkpoint feature/target order differs from contract')
    if payload.get('input_preprocessing',{}).get('coordinate_columns')!=contract['coordinate_names']:raise ValueError('Coordinate preprocessing order mismatch')
    vectors=[(payload['standardization_mean'],len(contract['feature_names']),False),
        (payload['standardization_std'],len(contract['feature_names']),True),
        (payload['input_preprocessing']['coordinate_mean'],len(contract['coordinate_names']),False),
        (payload['input_preprocessing']['coordinate_std'],len(contract['coordinate_names']),True)]
    for vector,width,positive in vectors:
        a=np.asarray(vector)
        if a.shape!=(width,) or not np.isfinite(a).all() or (positive and (a<=0).any()):raise ValueError('Invalid saved standardization')
    return model,payload,contract

def predict_dataset(data,model,payload,contract,device='cpu',batch_size=256):
    import torch
    if isinstance(batch_size,bool) or not isinstance(batch_size,int) or batch_size<=0:raise ValueError('Positive integer batch_size required')
    report=check_compatibility(data,contract)
    if not report['inference_allowed']:raise ValueError('Input compatibility unresolved: '+json.dumps(report))
    model.to(device).eval();scores=[];before=model.adjacency.detach().cpu().clone()
    xm=np.asarray(payload['standardization_mean']);xs=np.asarray(payload['standardization_std'])
    pre=payload['input_preprocessing'];zm=np.asarray(pre['coordinate_mean']);zs=np.asarray(pre['coordinate_std'])
    with torch.inference_mode():
        for start in range(0,len(data.cells),batch_size):
            rows=np.arange(start,min(start+batch_size,len(data.cells)))
            x,z=aligned_inputs(data,contract['feature_names'],contract['coordinate_names'],rows)
            x=np.ascontiguousarray((x.astype(np.float64)-xm)/xs,dtype=np.float32)
            z=np.ascontiguousarray((z.astype(np.float64)-zm)/zs,dtype=np.float32)
            if not np.isfinite(x).all() or not np.isfinite(z).all():raise ValueError('Nonfinite standardized inputs')
            scores.append(model(torch.from_numpy(x).to(device),torch.from_numpy(z).to(device)).sigmoid().cpu().numpy())
    if not torch.equal(before,model.adjacency.detach().cpu()):raise RuntimeError('Frozen graph changed during inference')
    result=pd.DataFrame(np.concatenate(scores),columns=contract['target_names']);result.insert(0,'cell_id',data.cells.cell_id.astype(str).to_numpy())
    if not np.isfinite(result.iloc[:,1:].to_numpy()).all():raise ValueError('Invalid output scores')
    return result,report
