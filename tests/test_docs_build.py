"""Documentation staging is offline and never evaluates notebook code."""
from pathlib import Path
import ast
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
import nbformat

SCRIPT=Path(__file__).resolve().parents[1]/'tools/build_docs.py'

class DocumentationStageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree=ast.parse(SCRIPT.read_text(encoding='utf8'))
        assert any(isinstance(n,ast.FunctionDef) and n.name=='stage_documents' for n in tree.body), 'Missing side-effect-free stage_documents API'
        spec=importlib.util.spec_from_file_location('build_docs',SCRIPT)
        cls.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.module)

    def fixture(self,root):
        for name in ['notebooks','tools','docs/source','coprojnet_tutorials','release']:(root/name).mkdir(parents=True,exist_ok=True)
        book=nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_markdown_cell('[Setup](../Installation.md) [Code](../coprojnet_tutorials/example.py)'),
            nbformat.v4.new_code_cell("raise RuntimeError('Never execute during docs build')",execution_count=1,
                outputs=[nbformat.v4.new_output('stream',text='Saved result\n')])])
        nbformat.write(book,root/'notebooks/01_example.ipynb')
        for name in ['Installation.md','Data.md']:(root/name).write_text('# '+name,encoding='utf8')
        for name in ['Manuscript_figures.md','User_data.md']:(root/'docs'/name).write_text('# '+name,encoding='utf8')
        (root/'coprojnet_tutorials/example.py').write_text("raise RuntimeError('Never import scientific code during docs build')",encoding='utf8')
        (root/'release/archive_manifest.csv').write_text('archive,sha256\n')

    def test_sources_outputs_links_and_no_execution(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            original=(root/'notebooks/01_example.ipynb').read_bytes()
            result=self.module.stage_documents(root)
            staged=nbformat.read(root/'docs/source/_generated/01_example.ipynb',4)
            self.assertEqual((root/'notebooks/01_example.ipynb').read_bytes(),original)
            self.assertEqual(staged.cells[1].outputs[0].text,'Saved result\n')
            self.assertIn('(Installation.md)',staged.cells[0].source)
            self.assertIn('../_static/downloads/coprojnet_tutorials/example.py',staged.cells[0].source)
            self.assertEqual((root/'docs/source/_static/downloads/notebooks/01_example.ipynb').read_bytes(),original)
            self.assertGreater(result['file_count'],0)

    def test_stale_generated_file_removed_but_authored_file_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);self.module.stage_documents(root)
            authored=root/'docs/source/custom.md';authored.write_text('# Keep')
            (root/'notebooks/01_example.ipynb').unlink()
            self.module.stage_documents(root)
            self.assertFalse((root/'docs/source/_generated/01_example.ipynb').exists())
            self.assertTrue(authored.exists())

    def test_user_guide_link_has_a_staged_target(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/'Installation.md').write_text('[User data](docs/User_data.md)',encoding='utf8')
            self.module.stage_documents(root)
            self.assertTrue((root/'docs/source/_generated/User_data.md').is_file())
            self.assertIn('(User_data.md)',(root/'docs/source/_generated/Installation.md').read_text(encoding='utf8'))

    def test_unsafe_previous_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/'docs/.staged-files.json').write_text(json.dumps({'files':['../../notebooks/01_example.ipynb']}))
            with self.assertRaises(ValueError):self.module.stage_documents(root)
            self.assertTrue((root/'notebooks/01_example.ipynb').exists())

    def test_generated_folder_redirect_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source';source.mkdir()
            outside=Path(d)/'outside';original=Path.resolve
            def redirect(path,*args,**kwargs):
                lexical=path.absolute()
                generated=source/'_generated'
                if lexical==generated or lexical.is_relative_to(generated):
                    return outside/lexical.relative_to(generated)
                return original(path,*args,**kwargs)
            with patch.object(Path,'resolve',redirect):
                with self.assertRaises(ValueError):self.module._generated_target(source,'_generated/new.md')

    def test_new_build_does_not_publish_stale_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            output=root/'docs/_build/html';output.mkdir(parents=True)
            (output/'removed.html').write_text('Old output')
            self.assertTrue(callable(getattr(self.module,'build_site',None)),'Missing fresh-output build_site API')
            def fake_build(args,check):
                fresh=Path(args[-1]);fresh.mkdir(parents=True,exist_ok=True)
                (fresh/'index.html').write_text('New output')
            with patch.object(self.module.subprocess,'run',side_effect=fake_build):
                self.module.build_site(root)
            self.assertTrue((output/'index.html').exists())
            self.assertFalse((output/'removed.html').exists())
            self.assertTrue(list((root/'docs/_build').glob('_previous/html-*/removed.html')))

if __name__=='__main__':unittest.main()
