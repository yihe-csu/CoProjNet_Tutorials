"""Small API regressions; the full real-data fit is executed in Tutorial6."""
from dataclasses import replace
from pathlib import Path
import importlib.util,json,tempfile,unittest
import numpy as np
import pandas as pd
from unittest.mock import patch
from scipy import sparse
from test_user_workflows import fixture
from coprojnet_tutorials.user_workflow import (
    prepare_training,fit_user_model,evaluate_predictions,
    split_groups,from_h5ad,load_pretrained,predict_dataset,
)

try:
    HAS_CORE=importlib.util.find_spec('torch') is not None and importlib.util.find_spec('src') is not None
except ModuleNotFoundError:HAS_CORE=False

@unittest.skipUnless(HAS_CORE,'Run model API tests in the configured CoProjNet scientific environment')
class UserTrainingTest(unittest.TestCase):
    def test_training_cache_tracks_shared_preprocessing_source(self):
        from coprojnet_tutorials import core as _shared
        from coprojnet_tutorials.modeling import run_contract
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);common=root/'common';common.mkdir()
            (common/'formal_config.json').write_text(json.dumps(dict(loss={},graph={},model={})))
            for name in ['X_expression_csr.npz','X_spatial.npy','target_labels.npy','expression_features.csv','target_schema.csv','split_assignments.parquet','metadata.parquet']:
                (common/name).write_bytes(b'fixture')
            source=root/'shared.py';source.write_text('# preprocessing version 1')
            with patch.object(_shared,'__file__',str(source)):
                _,before=run_contract({'root':root},0,42,'Full',{})
                source.write_text('# preprocessing version 2')
                _,after=run_contract({'root':root},0,42,'Full',{})
            self.assertNotEqual(before,after)
    def test_single_coordinate_plot_uses_actual_axis_and_scores(self):
        import matplotlib.pyplot as plt
        from coprojnet_tutorials.user_plots import spatial_predictions
        data=fixture();data=replace(data,coordinates=data.coordinates[:,:1],coordinate_names=('x',))
        predictions=pd.DataFrame({'cell_id':data.cells.cell_id,'t1':np.linspace(.1,.8,8),'t2':np.linspace(.2,.9,8)})
        def inspect(fig,*args,**kwargs):
            points=np.asarray(fig.axes[0].collections[0].get_offsets())
            np.testing.assert_allclose(points[:,0],data.coordinates[:,0]);np.testing.assert_allclose(points[:,1],predictions.t1)
            self.assertEqual(fig.axes[0].get_ylabel(),'Score');plt.close(fig)
        with patch('coprojnet_tutorials.user_plots.export',side_effect=inspect):spatial_predictions(data,predictions,Path('unused'),'one_dim',target='t1')
    def test_training_stats_ignore_test_values_and_graph_uses_train_labels(self):
        from src.graph import build_coprojection_graph
        data=fixture();split=split_groups(data,'section_id',['b'],['c'])
        td=prepare_training(data,split,'section_id')
        x=data.expression.toarray();x[-2:]=100000
        y=data.labels.copy();y[-2:]=1-y[-2:]
        changed=prepare_training(replace(data,expression=sparse.csr_matrix(x),labels=y),split,'section_id')
        np.testing.assert_array_equal(td.expression_standardization.mean,changed.expression_standardization.mean)
        np.testing.assert_array_equal(td.expression_standardization.std,changed.expression_standardization.std)
        np.testing.assert_array_equal(build_coprojection_graph(td.y_train).gcn_adjacency,build_coprojection_graph(changed.y_train).gcn_adjacency)
    def test_group_leak_and_validation_single_class_rejected(self):
        data=fixture();split=split_groups(data,'section_id',['b'],['c']);split[0]='validation'
        with self.assertRaises(ValueError):prepare_training(data,split,'section_id')
        split=split_groups(data,'section_id',['b'],['c']);y=data.labels.copy();y[4:6]=0
        with self.assertRaises(ValueError):prepare_training(replace(data,labels=y),split,'section_id')
    def test_dynamic_fit_reload_and_wrong_checkpoint_hash(self):
        data=fixture();split=split_groups(data,'section_id',['b'],['c'])
        with tempfile.TemporaryDirectory() as directory:
            record,out=fit_user_model(data,split,Path(directory)/'run',group_key='section_id',max_epochs=2,patience=2,device='cpu',model_options={'hidden_dim':16,'ffn_dim':32,'spatial_hidden_dim':8})
            self.assertEqual(record['dimensions'],dict(genes=3,coordinates=2,targets=2))
            with patch.object(Path,'read_bytes',side_effect=AssertionError('Use streamed checkpoint hashing')):
                model,payload,contract=load_pretrained(out/'best_checkpoint.pt',out/'input_contract.json')
            pred,report=predict_dataset(data,model,payload,contract)
            self.assertEqual(pred.shape,(8,3));self.assertTrue(report['inference_allowed'])
            table=evaluate_predictions(data,pred,np.array([6,7]));self.assertEqual(len(table),2)
            wrong={**contract,'checkpoint_sha256':'0'*64};(out/'wrong.json').write_text(json.dumps(wrong))
            with self.assertRaises(ValueError):load_pretrained(out/'best_checkpoint.pt',out/'wrong.json')
    def test_h5ad_identity_layer_and_unassayed_labels(self):
        import anndata as ad
        data=fixture()
        a=ad.AnnData(X=data.expression.copy(),obs=data.cells.set_index('cell_id'));a.var_names=list(data.genes)
        a.layers['measured']=data.expression.copy()*2
        for i,name in enumerate(data.coordinate_names):a.obs[name]=data.coordinates[:,i]
        for i,name in enumerate(data.targets):a.obs[name]=data.labels[:,i]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'input.h5ad';a.write_h5ad(path)
            actual=from_h5ad(path,layer='measured',coordinate_columns=data.coordinate_names,target_columns=data.targets,definition=data.definition)
            np.testing.assert_array_equal(actual.expression.toarray(),data.expression.toarray()*2)
            self.assertEqual(list(actual.cells.cell_id),list(data.cells.cell_id))
            a.obs['t1']=np.nan;a.write_h5ad(path)
            with self.assertRaises(ValueError):from_h5ad(path,coordinate_columns=data.coordinate_names,target_columns=data.targets,definition=data.definition)

    def test_h5ad_missing_group_identity_rejected_before_string_conversion(self):
        import anndata as ad
        data=fixture();a=ad.AnnData(X=data.expression.copy(),obs=data.cells.set_index('cell_id'));a.var_names=list(data.genes)
        for i,name in enumerate(data.coordinate_names):a.obs[name]=data.coordinates[:,i]
        a.obs['animal_id']=['a']*4+['b']*2+['c']*2
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'input.h5ad';a.obs.loc[a.obs.index[0],'section_id']=None;a.write_h5ad(path)
            with self.assertRaises(ValueError):from_h5ad(path,coordinate_columns=data.coordinate_names,definition=data.definition)
            a.obs['section_id']=list(data.cells.section_id);a.obs.loc[a.obs.index[0],'animal_id']=None;a.write_h5ad(path)
            with self.assertRaises(ValueError):from_h5ad(path,coordinate_columns=data.coordinate_names,animal_key='animal_id',definition=data.definition)

if __name__=='__main__':unittest.main()
