"""CLI input, download and output-preservation behavior without model weights."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from omni_reason import assets, cli


class ModelCLITests(unittest.TestCase):
    def test_source_entry_dry_run_needs_no_runtime_packages(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            args = ['--example', 'colorization', '--dry-run',
                    '--output', str(Path(directory)/'answer'), '--assets', str(Path(directory)/'assets')]
            result = subprocess.run([sys.executable, '-S', str(root/'model/run.py'), *args],
                                    cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Required assets', result.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_doctor_failure_neither_downloads_nor_generates(self):
        with patch('omni_reason.diagnostics.doctor', return_value={'status':'FAIL', 'errors':['No CUDA']}), \
                patch.object(assets, 'prepare_assets') as fetch, patch.object(cli, 'generate') as generate, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(['--backend', 'cuda', '--doctor']), 2)
        self.assertEqual(json.loads(output.getvalue())['status'], 'FAIL')
        fetch.assert_not_called()
        generate.assert_not_called()

    def test_missing_runtime_returns_installation_help(self):
        with patch.dict(sys.modules, {'torch': None}), patch.object(assets, 'prepare_assets') as fetch, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['--backend', 'cuda', '--output', '/nonexistent/omni-test-answer']), 2)
        self.assertIn('model/README.md', error.getvalue())
        self.assertIn('--doctor', error.getvalue())
        fetch.assert_not_called()

    def test_examples_bind_only_inputs_and_references(self):
        for example, ref_count in [('robot', 0), ('colorization', 1)]:
            args = cli.parser().parse_args(['--example', example])
            prompt, files, sources, refs = cli.inputs(args)
            self.assertTrue(prompt.strip())
            self.assertEqual(len(sources), 1)
            self.assertEqual(len(refs), ref_count)
            self.assertFalse({x['role'] for x in files} - {'input', 'reference'})
            self.assertNotIn('target', ' '.join(sources+refs).lower())

    def test_fixed_example_rejects_overridden_instruction(self):
        args = cli.parser().parse_args(['--example', 'robot', '--prompt', 'different'])
        with self.assertRaisesRegex(ValueError, 'fixed examples'):
            cli.inputs(args)

    def test_custom_inputs_reach_the_same_generation_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'input.mp4').write_bytes(b'input')
            (root/'ref.png').write_bytes(b'reference')
            (root/'prompt.txt').write_text('变成红色', encoding='utf-8')
            output=root/'answer'
            args=['--source',str(root/'input.mp4'),'--ref',str(root/'ref.png'),
                  '--prompt-file',str(root/'prompt.txt'),'--output',str(output),
                  '--backend','cuda','--resident','--frames','49','--seed','7']
            fake_torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True))
            with patch.dict(sys.modules,{'torch':fake_torch}), \
                    patch.object(assets,'prepare_assets',return_value={'model_index.json':root/'model_index.json'}), \
                    patch.object(cli,'generate',return_value=([output/'sample_000.mp4'],output/'inference-config.json')) as generate:
                with contextlib.redirect_stdout(io.StringIO()) as captured:
                    self.assertEqual(cli.main(args),0)
                resolved, paths, prompt, sources, refs=generate.call_args.args
                self.assertEqual(prompt,'变成红色')
                self.assertEqual(sources,[str(root/'input.mp4')])
                self.assertEqual(refs,[str(root/'ref.png')])
                self.assertEqual((resolved.frames,resolved.seed,resolved.resident),(49,7,True))
                self.assertIn(str(output/'sample_000.mp4'),captured.getvalue())

    def test_verified_download_reuses_bytes_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            raw=b'expected'
            row={'path':'transformer/shard.safetensors','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            def download(name,target,revision):
                (target/name).parent.mkdir(parents=True)
                (target/name).write_bytes(raw)
            with patch.object(assets,'download_file',side_effect=download) as fetch:
                assets.prepare_assets(root,[row],'a'*40)
                assets.prepare_assets(root,[row],'a'*40)
                fetch.assert_called_once()
                (root/row['path']).write_bytes(b'corrupt!')
                with self.assertRaisesRegex(ValueError,'SHA-256 mismatch: .*Delete .*shard.safetensors and rerun'):
                    assets.prepare_assets(root,[row],'a'*40)
                fetch.assert_called_once()

    def test_offline_assets_never_trigger_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(assets,'download_file') as fetch:
                with self.assertRaisesRegex(ValueError,'Missing local asset'):
                    assets.prepare_assets(Path(directory),[{'path':'missing','bytes':1,'sha256':'0'*64}],None,True)
                fetch.assert_not_called()

    def test_example_revision_does_not_change_model_or_legacy_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root/'examples/colorization/input.mp4'
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(b'previous user cache')
            example = assets.resource('examples.json')['colorization']
            with patch.object(assets, 'prepare_assets', return_value={}) as prepare, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(['--example', 'colorization', '--download-only',
                                           '--assets', directory]), 0)
            model_call, example_call = prepare.call_args_list
            self.assertEqual(model_call.args[2], assets.resource('weights.json')['hf_runtime_commit'])
            self.assertEqual(example_call.args[2], example['hf_revision'])
            self.assertEqual(example_call.args[1], example['files'])
            self.assertTrue(all(x['path'].startswith('examples/colorization-bbb/') for x in example['files']))
            self.assertEqual(legacy.read_bytes(), b'previous user cache')

    def test_asset_paths_cannot_escape_the_download_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ['../escape','/absolute','a\\b']:
                with self.assertRaises(ValueError):
                    assets.within(Path(directory),name)

    def test_training_export_verifies_frozen_components_and_changed_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ['model_index.json', 'transformer/config.json',
                     'transformer/diffusion_pytorch_model.safetensors']
            files = {}
            for name in names:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(name.encode())
                files[name] = {'bytes': path.stat().st_size,
                               'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            receipt = {'schema': 'omni-reason-trained-model-v1', 'portable': True, 'files': files}
            (root/'export.json').write_text(json.dumps(receipt))
            frozen = [{'path': name, **files[name]} for name in names[:2]]
            with patch.object(assets, 'model_files', return_value=frozen):
                self.assertEqual(set(assets.trained_model_files(root)), set(names))
                (root/names[-1]).write_bytes(b'x'*files[names[-1]]['bytes'])
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch: .*Export the checkpoint again'):
                    assets.trained_model_files(root)
                receipt['files'][names[0]]['sha256'] = '0'*64
                (root/'export.json').write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, 'Frozen component differs'):
                    assets.trained_model_files(root)

    def test_training_export_never_downloads_published_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            video=root/'input.mp4';video.write_bytes(b'input')
            args=['--source',str(video),'--prompt','Segment it','--checkpoint',str(root/'trained'),
                  '--download-only','--offline']
            with patch.object(assets,'trained_model_files',return_value={}) as verify, \
                    patch.object(assets,'prepare_assets') as fetch, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args),0)
                verify.assert_called_once_with(root/'trained')
                fetch.assert_not_called()

    def test_dry_run_creates_nothing_and_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            args=['--assets',str(root/'assets'),'--output',str(root/'answer'),'--dry-run']
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()) as error, \
                    patch.object(assets,'prepare_assets') as fetch:
                self.assertEqual(cli.main(args),0)
                self.assertEqual(list(root.iterdir()),[])
                (root/'answer').mkdir()
                sentinel=root/'answer/keep.txt';sentinel.write_text('keep')
                self.assertEqual(cli.main(args),0)
                self.assertEqual(cli.main(args[:-1]),2)
                self.assertIn('Output already exists',error.getvalue())
                self.assertEqual(sentinel.read_text(),'keep')
                fetch.assert_not_called()

    def test_download_failure_keeps_the_hub_error_text(self):
        hub = SimpleNamespace(hf_hub_download=Mock(side_effect=OSError('401 Client Error: gated repository')))
        with patch.dict(sys.modules, {'huggingface_hub': hub}):
            with self.assertRaisesRegex(ValueError, 'HF download failed .*401 Client Error: gated repository') as caught:
                assets.download_file('model_index.json', Path('/nonexistent'), 'a'*40)
        self.assertIsInstance(caught.exception.__cause__, OSError)

    def test_checkpoint_dry_run_reports_example_size_in_megabytes(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as output:
            root=Path(directory)
            self.assertEqual(cli.main(['--checkpoint',str(root/'trained'),'--output',str(root/'answer'),'--dry-run']),0)
        self.assertIn('Required assets: 1.6 MB',output.getvalue())

    def test_invalid_generation_settings_fail_before_downloading(self):
        for extra in [['--frames','24'],['--bucket','33','448'],['--steps','1'],['--cfg-scale','-1']]:
            with patch.object(assets,'prepare_assets') as fetch,contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(['--dry-run']+extra),2)
                fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
