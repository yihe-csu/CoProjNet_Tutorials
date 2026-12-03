"""Spatial summaries retain true coordinates and outer-test identities."""
import numpy as np
from .data import prediction,rows_for

def slice_data(pfc,section='IT_slice_11'):
    ix=np.flatnonzero(pfc['cells'].slice.eq(section))
    assert len(ix)==5659 if section=='IT_slice_11' else len(ix)>0
    fold=next(k for k in range(5) if set(ix).issubset(set(rows_for(pfc,k,'test'))))
    p=np.mean([prediction(pfc,'Full',s)[ix] for s in [42,43,44]],axis=0)
    frame=pfc['cells'].iloc[ix].copy();frame['outer_fold']=fold
    return frame,p,pfc['y'][ix]


