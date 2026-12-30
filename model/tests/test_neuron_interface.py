"""CPU-only contract tests for allocation, lazy dispatch and safe failure paths."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omni_reason import cli
from omni_reason.neuron import topology


class NeuronContractTests(unittest.TestCase):
    def test_all_supported_layouts(self):
        for count,cp in [(1,1),(2,1),(4,2),(8,4),(16,8)]:
            result=topology.topology({'OMNI_NEURON_CHIPS':str(count)})
            self.assertEqual(result['cp'],cp);self.assertEqual(result['ranks'],count*4)
            self.assertEqual(result['tp'],4)
        for bad in ['0','3','32','four']:
            with self.assertRaises(ValueError):topology.topology({'OMNI_NEURON_CHIPS':bad})

    def test_placement_and_existing_allocation_cannot_disagree(self):
        for value in ['1,2','0,0','0,2','16','0,1,2','2,3,4,5','-1','']:
            with self.assertRaises(ValueError):topology.chip_ids(value)
        self.assertEqual(topology.chip_ids('8,9,10,11'),[8,9,10,11])
        with self.assertRaises(ValueError):topology.environment([2,3],base={'NEURON_RT_VISIBLE_CORES':'0-7'})
        env=topology.environment([2,3],base={})
        self.assertEqual(env['NEURON_RT_VISIBLE_CORES'],'8-15')
        self.assertEqual(env['OMNI_CFG_GATHER_LAYOUT'],'paired')
        self.assertEqual(topology.environment([0,1,2,3],base={})['OMNI_CFG_GATHER_LAYOUT'],'global')

    @unittest.skipIf(__import__('sys').platform=='win32','POSIX device allocation')
    def test_leases_exclude_overlapping_workers_and_release_after_failure(self):
        with tempfile.TemporaryDirectory() as root:
            with topology.ChipLease([0,1],root):
                with self.assertRaises(RuntimeError):topology.ChipLease([1],root).acquire()
                with topology.ChipLease([2,3],root):pass
            with topology.ChipLease([0,1],root):pass

    def test_cp_is_explicit_and_dry_run_avoids_downloads(self):
        with patch.object(cli.assets,'prepare_assets',side_effect=AssertionError('download')):
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(['--backend','trainium','--chip-ids','0,1,2,3','--dry-run']),2)
                self.assertEqual(cli.main(['--backend','trainium','--chip-ids','0,1,2,3','--advanced-cp','--dry-run']),0)

    def test_unavailable_runtime_fails_before_assets(self):
        with patch('omni_reason.neuron.interface.doctor',return_value={'status':'FAIL'}), \
             patch.object(cli.assets,'prepare_assets',side_effect=AssertionError('download')):
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(['--backend','trainium','--example','robot']),2)

    def test_backend_follows_the_host_unless_chosen(self):
        self.assertEqual(cli.parser().parse_args([]).backend,'auto')
        for devices,expected in [([Path('/dev/neuron0')],'trainium'),([],'cuda')]:
            with patch.object(cli.Path,'glob',return_value=iter(devices)):
                self.assertEqual(cli.detect_backend(),expected)
        for host,extra,expected in [('trainium',[],'trainium'),('cuda',[],'cuda'),
                                    ('trainium',['--backend','cuda'],'cuda'),
                                    ('cuda',['--backend','trainium'],'trainium')]:
            with patch.object(cli,'detect_backend',return_value=host), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(['--dry-run',*extra]),0)
            self.assertIn(f'"backend": "{expected}"',output.getvalue())

    def test_missing_accelerator_names_both_guides_before_downloading(self):
        fake_torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))
        with patch.object(cli,'detect_backend',return_value='cuda'),patch.dict('sys.modules',{'torch':fake_torch}), \
             patch.object(cli.assets,'prepare_assets',side_effect=AssertionError('download')), \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(cli.main(['--output','/nonexistent/omni-test-answer']),2)
        self.assertIn('model/trainium.md',error.getvalue());self.assertIn('model/cuda.md',error.getvalue())

    def test_trainium_rejects_cuda_only_options(self):
        args=cli.parser().parse_args(['--backend','trainium','--optimization','compiled'])
        from omni_reason.neuron.interface import validate
        with self.assertRaises(ValueError):validate(args)

    def test_training_export_is_accepted_and_verified_as_an_export(self):
        from omni_reason.neuron.interface import validate
        args=cli.parser().parse_args(['--backend','trainium','--checkpoint','exports/first'])
        self.assertEqual(validate(args),[0])
        from omni_reason.neuron import engine as engine_module
        with tempfile.TemporaryDirectory() as root:
            export=Path(root)/'export';export.mkdir();(export/'export.json').write_text('{}')
            release=Path(root)/'release';release.mkdir()
            self.assertTrue(engine_module.Engine(export,Path(root)/'rt1').export)
            self.assertFalse(engine_module.Engine(release,Path(root)/'rt2').export)
            self.assertTrue(engine_module.Engine(release,Path(root)/'rt3',export=True).export)
            stop=RuntimeError('stop after asset verification')
            with patch.object(engine_module.sys,'platform','linux'), \
                    patch.object(engine_module.Path,'is_char_device',return_value=True), \
                    patch('importlib.util.find_spec',return_value=object()), \
                    patch('omni_reason.assets.trained_model_files',side_effect=stop) as verify, \
                    patch('omni_reason.assets.prepare_assets',side_effect=AssertionError('release check')), \
                    patch.object(engine_module.ChipLease,'acquire'),patch.object(engine_module.ChipLease,'close'):
                with self.assertRaises(RuntimeError):
                    engine_module.Engine(export,Path(root)/'rt4').start()
                verify.assert_called_once_with(export.resolve())


if __name__=='__main__':unittest.main()
