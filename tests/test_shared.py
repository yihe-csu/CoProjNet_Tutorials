"""Regression checks for shared paths, hashes and exact numeric preprocessing."""
from pathlib import Path
import hashlib
import os
import tempfile
import unittest
import sys
from unittest.mock import patch
import numpy as np

from coprojnet_tutorials.core import (
    resolve_project, file_sha256, standardization_statistics, standardize_pair,
)


class SharedUtilitiesTest(unittest.TestCase):
    def _project(self, root):
        (root/'coprojnet_tutorials').mkdir()
        (root/'vendor/CoProjNet/src').mkdir(parents=True)
        (root/'vendor/CoProjNet/src/model.py').write_text('# test source',encoding='utf8')

    def test_user_setup_is_independent_of_common_pack(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{},clear=True):
            root=Path(tmp);self._project(root);(root/'notebooks').mkdir()
            actual=resolve_project(root/'notebooks')
            self.assertEqual(actual,(root.resolve(),root/'data',root/'outputs'))
            self.assertTrue(actual[2].is_dir())
            with self.assertRaises(FileNotFoundError):resolve_project(root,require_common=True)
            (root/'data/common').mkdir(parents=True)
            (root/'data/common/metadata.parquet').write_bytes(b'fixture')
            self.assertEqual(resolve_project(root,require_common=True),actual)

    def test_data_and_output_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self._project(root)
            env={'COPROJNET_TUTORIAL_DATA':str(root/'custom-input'),'COPROJNET_TUTORIAL_OUTPUT':str(root/'custom-output')}
            with patch.dict(os.environ,env,clear=True):
                _,data,out=resolve_project(root)
            self.assertEqual(data,root/'custom-input');self.assertEqual(out,root/'custom-output')

    def test_wrong_imported_checkout_is_rejected(self):
        import types
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{},clear=True):
            root=Path(tmp);self._project(root)
            other=types.ModuleType('src.model');other.__file__=str(root/'other/model.py')
            with patch.dict('sys.modules',{'src.model':other}):
                with self.assertRaises(RuntimeError):resolve_project(root)

    def test_streamed_hash_matches_standard_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'asset.bin';binary=bytes(range(256))*10000;p.write_bytes(binary)
            self.assertEqual(file_sha256(p),hashlib.sha256(binary).hexdigest())

    def test_package_only_preimport_rejects_another_checkout(self):
        import types
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{},clear=True),patch.dict(sys.modules,{}):
            root=Path(tmp);self._project(root)
            sys.modules.pop('src.model',None)
            old=types.ModuleType('src');old.__file__=str(root/'old/src/__init__.py')
            old.__path__=[str(root/'old/src')];sys.modules['src']=old
            with self.assertRaises(RuntimeError):resolve_project(root)

    def test_selected_source_root_gets_import_precedence(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{},clear=True),patch.dict(sys.modules,{}):
            root=Path(tmp);self._project(root);code=str((root/'vendor/CoProjNet').resolve())
            for name in list(sys.modules):
                if name=='src' or name.startswith('src.'):sys.modules.pop(name)
            with patch.object(sys,'path',['/another-checkout',code]):
                resolve_project(root)
                self.assertEqual(sys.path[0],code)

    def test_statistics_preserve_float64_accumulation_and_constant_columns(self):
        x=np.array([[.1,5],[.3,5],[.7,5]],dtype=np.float32)
        mean,std=standardization_statistics(x)
        np.testing.assert_array_equal(mean,x.mean(0,dtype=np.float64))
        expected=x.std(0,dtype=np.float64);expected[expected==0]=1
        np.testing.assert_array_equal(std,expected)

    def test_standardization_preserves_original_cast_order(self):
        x=np.array([[1.00000009,2.25],[3.5,4.5]],dtype=np.float64)
        z=np.array([[.25,3],[.75,4]],dtype=np.float64)
        xm=np.array([.125,1.25]);xs=np.array([.75,2.5]);zm=np.array([.5,2]);zs=np.array([.25,3])
        a,b=standardize_pair(x,z,xm,xs,zm,zs)
        np.testing.assert_array_equal(a,((x.astype(np.float32).astype(np.float64)-xm)/xs).astype(np.float32))
        np.testing.assert_array_equal(b,((z.astype(np.float32).astype(np.float64)-zm)/zs).astype(np.float32))
        self.assertTrue(a.flags.c_contiguous and b.flags.c_contiguous)
        with self.assertRaises(ValueError):standardize_pair(x,z,xm,[0,0],zm,zs)

if __name__=='__main__':unittest.main()
