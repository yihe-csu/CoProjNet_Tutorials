"""User data identity, split isolation and deployment compatibility regressions."""
from dataclasses import replace
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse
from coprojnet_tutorials.user_workflow import (
    UserDataset,validate_dataset,save_user_dataset,load_user_dataset,
    input_fingerprint,split_groups,select_section_rows,
    check_compatibility,display_target,
)

def fixture():
    cells=pd.DataFrame(dict(cell_id=[f'c{i}' for i in range(8)],section_id=['a']*4+['b']*2+['c']*2))
    return UserDataset(sparse.csr_matrix(np.arange(24,dtype=np.float32).reshape(8,3)),np.arange(16).reshape(8,2).astype(float),cells,
        ('g1','g2','g3'),('x','y'),('t1','t2'),np.tile([[0,1],[1,0]],(4,1)).astype(np.float32),
        dict(dataset_id='example',expression=dict(id='measured',unit='units',normalization='none'),coordinates=dict(id='native',unit='um',frame='shared native frame'),label_definition='measured labels'))

class UserDataTest(unittest.TestCase):
    def test_user_bundle_hashing_does_not_materialize_whole_files(self):
        data=fixture()
        with tempfile.TemporaryDirectory() as d,patch.object(Path,'read_bytes',side_effect=AssertionError('Use streamed file hashing')):
            save_user_dataset(data,Path(d)/'bundle')
            actual=load_user_dataset(Path(d)/'bundle')
            np.testing.assert_array_equal(actual.labels,data.labels)
    def test_identity_roundtrip_and_label_join(self):
        data=fixture()
        with tempfile.TemporaryDirectory() as d:
            save_user_dataset(data,Path(d)/'bundle');actual=load_user_dataset(Path(d)/'bundle')
            np.testing.assert_array_equal(actual.labels,data.labels)
            self.assertEqual(input_fingerprint(actual,data.genes,data.coordinate_names),input_fingerprint(data,data.genes,data.coordinate_names))
    def test_missing_labels_and_duplicate_ids_rejected(self):
        data=fixture();cells=data.cells.copy();cells.loc[1,'cell_id']='c0'
        with self.assertRaises(ValueError):validate_dataset(replace(data,cells=cells))
        labels=data.labels.copy();labels[0,0]=np.nan
        with self.assertRaises(ValueError):validate_dataset(replace(data,labels=labels),require_labels=True)
        with self.assertRaises(ValueError):validate_dataset(replace(data,labels=None),require_labels=True)
    def test_groups_disjoint_and_unknown_group_rejected(self):
        split=split_groups(fixture(),'section_id',['b'],['c'])
        self.assertEqual(list(split),['train']*4+['validation']*2+['test']*2)
        with self.assertRaises(ValueError):split_groups(fixture(),'section_id',['b'],['b'])
        with self.assertRaises(ValueError):split_groups(fixture(),'section_id',['absent'],['c'])
    def test_gene_reordering_preserves_fingerprint(self):
        data=fixture();reordered=replace(data,genes=('g3','g1','g2'),expression=data.expression[:,[2,0,1]])
        self.assertEqual(input_fingerprint(data,data.genes,data.coordinate_names),input_fingerprint(reordered,data.genes,data.coordinate_names))
    def test_invalid_numeric_features_rejected(self):
        data=fixture();x=data.expression.toarray();x[0,0]=np.nan
        with self.assertRaises(ValueError):validate_dataset(replace(data,expression=sparse.csr_matrix(x)))
        with self.assertRaises(ValueError):validate_dataset(replace(data,coordinates=np.zeros((7,2))))

    def test_section_identity_required(self):
        data=fixture()
        with self.assertRaises(ValueError):validate_dataset(replace(data,cells=data.cells.drop(columns='section_id')))

    def test_shuffled_label_rows_join_by_id(self):
        data=fixture()
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'bundle';save_user_dataset(data,folder)
            labels=pd.read_csv(folder/'labels.csv').iloc[::-1];labels.to_csv(folder/'labels.csv',index=False)
            (folder/'input_manifest.json').unlink()
            actual=load_user_dataset(folder)
            np.testing.assert_array_equal(actual.labels,data.labels)

    def test_group_ids_preserve_leading_zeros(self):
        data=fixture();cells=data.cells.copy();cells['section_id']=['01']*4+['1']*2+['02']*2
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bundle';save_user_dataset(replace(data,cells=cells),path)
            actual=load_user_dataset(path)
            self.assertEqual(list(actual.cells.section_id),list(cells.section_id))
            split=split_groups(actual,'section_id',['1'],['02'])
            self.assertEqual(list(split),['train']*4+['validation']*2+['test']*2)

    def test_blank_group_ids_rejected(self):
        data=fixture();cells=data.cells.copy();cells['animal_id']=['a']*4+[' ']*2+['b']*2
        with self.assertRaises(ValueError):split_groups(replace(data,cells=cells),'animal_id',['a'],['b'])

    def test_repeated_section_names_resolved_by_animal(self):
        data=fixture();cells=data.cells.copy();cells['section_id']='same_section';cells['animal_id']=['a']*4+['b']*2+['c']*2
        actual=replace(data,cells=cells)
        np.testing.assert_array_equal(select_section_rows(actual,np.array([6,7])),[6,7])
        with self.assertRaises(ValueError):select_section_rows(actual,np.array([6]))

class DeploymentTest(unittest.TestCase):
    def contract(self):
        d=fixture();return dict(contract_version=1,feature_names=list(d.genes),coordinate_names=list(d.coordinate_names),target_names=list(d.targets),
            expression_definition=d.definition['expression'],coordinate_definition=d.definition['coordinates'],
            verified_source_fingerprints=[input_fingerprint(d,d.genes,d.coordinate_names)],external_semantics_resolved=False,unresolved=['U1','U2','U3'])
    def test_exact_source_replay_and_gene_order(self):
        d=fixture();report=check_compatibility(d,self.contract());self.assertEqual(report['allowed_scope'],'verified_source_replay')
        self.assertTrue(report['inference_allowed']);self.assertFalse(report['external_deployment_allowed'])
    def test_structurally_matching_new_data_still_blocked(self):
        d=fixture();x=d.expression.copy();x[0,0]=2
        report=check_compatibility(replace(d,expression=x),self.contract())
        self.assertTrue(report['structural_pass']);self.assertFalse(report['inference_allowed'])
    def test_missing_gene_and_changed_coordinate_definition(self):
        d=fixture();r=check_compatibility(replace(d,genes=('g1','g2'),expression=d.expression[:,:2]),self.contract())
        self.assertFalse(r['structural_pass']);self.assertIn('g3',r['missing_genes'])
        meta={**d.definition,'coordinates':dict(id='different',unit='px',frame='image')}
        self.assertFalse(check_compatibility(replace(d,definition=meta),self.contract())['inference_allowed'])
    def test_caller_flag_does_not_resolve_original_semantics(self):
        d=fixture();c=self.contract();c['external_semantics_resolved']=True;c['verified_source_fingerprints']=[]
        self.assertFalse(check_compatibility(d,c)['inference_allowed'])

    def test_display_target_uses_loaded_model_outputs(self):
        self.assertEqual(display_target({'target_names':['custom_A','custom_B']}),'custom_A')
        self.assertEqual(display_target({'target_names':['custom_A','custom_B']},'custom_B'),'custom_B')
        with self.assertRaises(ValueError):display_target({'target_names':['custom_A']},'BLA-I')

if __name__=='__main__':unittest.main()
