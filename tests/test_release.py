"""Public source selection, metadata integrity and reversible export checks."""
from pathlib import Path
import csv
import importlib.util
import json
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('release_tool',ROOT/'tools/prepare_release.py')
release=importlib.util.module_from_spec(spec);spec.loader.exec_module(release)


class ReleaseTest(unittest.TestCase):
    def test_public_selection_excludes_generated_author_and_data_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rel in ['README.md','notebooks/example.ipynb','coprojnet_tutorials/runtime.py',
                        '.github/workflows/docs.yml','author_artifacts/log.txt','docs/_build/index.html',
                        'docs/source/_generated/old.ipynb','docs/source/_static/downloads/old.py',
                        'data/model.pt','outputs/result.csv','.venv-docs/state.txt','private_notes.md',
                        'notebooks/checkpoint.pt','coprojnet_tutorials/cache.npz','vendor/CoProjNet/unused.h5ad']:
                p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
            self.assertEqual({p.relative_to(root).as_posix() for p in release.public_files(root)},
                {'README.md','notebooks/example.ipynb','coprojnet_tutorials/runtime.py','.github/workflows/docs.yml'})

    def test_public_sources_have_current_checksums(self):
        self.assertEqual(release.check_release(ROOT),[])

    def test_changed_source_hash_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'README.md';p.write_text('original')
            release.refresh(root);p.write_text('changed')
            self.assertTrue(any('README.md' in e for e in release.check_release(root)))

    def test_private_author_paths_are_not_in_public_release_metadata(self):
        for p in (ROOT/'release').rglob('*'):
            if p.is_file():
                text=p.read_text(encoding='utf8')
                for needle in ['/home/heyi','CPU_heyi','E:\\Jupyter_lab_root','F:/CoProjNet']:
                    self.assertNotIn(needle,text,str(p))

    def test_export_refuses_existing_and_nested_destinations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'README.md').write_text('fixture')
            with self.assertRaises(ValueError):release.export_public(root,root/'nested')
            with self.assertRaises(FileExistsError):release.export_public(root,root)

    def test_export_matches_current_public_source_and_includes_vendor_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'public'
            receipt=release.export_public(ROOT,target)
            self.assertGreater(receipt['files'],80)
            self.assertTrue((target/'vendor/CoProjNet/LICENSE').is_file())
            self.assertTrue((target/'LICENSE').is_file())
            self.assertTrue((target/'.gitattributes').is_file())
            self.assertEqual(release.check_release(target),[])
            self.assertFalse((target/'author_artifacts').exists())
            self.assertFalse((target/'docs/_build').exists())
            for p in release.public_files(ROOT):
                self.assertEqual(p.read_bytes(),(target/p.relative_to(ROOT)).read_bytes())

if __name__=='__main__':unittest.main()
