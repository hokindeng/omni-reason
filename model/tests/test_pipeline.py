"""Component serialization checks; run in the model environment."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import inspect
from omni_reason import OmniReasonPipeline
from omni_reason.cli import parser
from omni_reason import OmniReasonTransformer, OmniReasonScheduler
from omni_reason._vendor.reason.model.transformer.patchify import patch_coords


class ComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = OmniReasonTransformer(dim=64, layers=2, heads=4, head_dim=16,
                                          in_channels=16, out_channels=16, caption_dim=40).eval()
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.normal_(std=0.1)
        self.inputs = dict(tokens=torch.randn(1,12,16), timesteps=torch.ones(1,12),
                           positions=patch_coords(1,3,4,1), context=torch.randn(1,8,40))

    def test_transformer_round_trip_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            self.model.save_pretrained(directory)
            loaded = OmniReasonTransformer.from_pretrained(directory)
            original = self.model.state_dict()
            restored = loaded.state_dict()
            self.assertEqual(original.keys(), restored.keys())
            for name, tensor in original.items():
                self.assertEqual(tensor.dtype, restored[name].dtype, name)
                self.assertTrue(torch.equal(tensor, restored[name]), name)
            # CPU BLAS may choose different arithmetic for unaligned mmap
            # storage. Check the default loader's exact tensors above, then
            # compare computation with equally aligned CPU allocations.
            # Keep exact equality; do not relax this to a numeric tolerance.
            loaded = OmniReasonTransformer.from_pretrained(directory, disable_mmap=True)
            self.assertTrue(torch.equal(self.model(**self.inputs), loaded(**self.inputs)))

    def test_cli_and_python_api_share_generation_defaults(self):
        args = parser().parse_args([])
        parameters = inspect.signature(OmniReasonPipeline.__call__).parameters
        expected = {'num_frames': args.frames, 'height': args.bucket[0], 'width': args.bucket[1],
                    'num_inference_steps': args.steps, 'guidance_scale': args.cfg_scale, 'seed': args.seed,
                    'optimization':args.optimization}
        for name, value in expected.items():
            self.assertEqual(parameters[name].default, value, name)

    def test_hub_load_defaults_to_cli_revision_and_includes_agreements(self):
        from omni_reason.assets import resource
        from diffusers import DiffusionPipeline
        with patch('huggingface_hub.snapshot_download',return_value='/fake-snapshot') as download, \
             patch.object(DiffusionPipeline,'from_pretrained',return_value='loaded'):
            self.assertEqual(OmniReasonPipeline.from_pretrained('Omni-Reason/Omni-Reason-1'),'loaded')
            self.assertEqual(download.call_args.kwargs['revision'],resource('weights.json')['hf_runtime_commit'])
            self.assertTrue({'NOTICE','licenses/*'} <= set(download.call_args.kwargs['allow_patterns']))
            OmniReasonPipeline.from_pretrained('Omni-Reason/Omni-Reason-1',revision='user-selected')
            self.assertEqual(download.call_args.kwargs['revision'],'user-selected')

    def test_pipeline_save_carries_notices_with_component_output(self):
        from diffusers import DiffusionPipeline
        with tempfile.TemporaryDirectory() as d, patch.object(DiffusionPipeline,'save_pretrained'):
            pipe=OmniReasonPipeline.__new__(OmniReasonPipeline)
            pipe.save_pretrained(d)
            self.assertIn('Gemma is provided under',(Path(d)/'NOTICE').read_text())
            self.assertEqual(len(list((Path(d)/'licenses').glob('*.txt'))),4)

    def test_scheduler_round_trip_preserves_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            scheduler = OmniReasonScheduler(base_shift=0.8, max_shift=1.7, terminal=0.15)
            scheduler.save_pretrained(directory)
            loaded = OmniReasonScheduler.from_pretrained(directory)
            for steps, tokens in [(25,448), (50,784)]:
                self.assertTrue(torch.equal(scheduler.sigmas(steps,tokens),loaded.sigmas(steps,tokens)))


if __name__ == '__main__':
    unittest.main()
