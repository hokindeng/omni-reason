"""CPU contract test: Trainium prefix reuse (--optimization fast) equals the full unconditioned pass."""
import unittest

import torch

from omni_reason.components import OmniReasonTransformer
from omni_reason.neuron.compute import RequestCompute
from omni_reason.neuron.prefix import PrefixRequestCompute
from omni_reason._vendor.reason.data.packing import AlignmentType, Condition, RoleType, build_example, collate
from omni_reason._vendor.reason.model.diffusion import FlowMatchScheduler


class PrefixReuseTests(unittest.TestCase):
    def test_cached_unconditioned_pass_matches_full_pass(self):
        torch.manual_seed(0)
        model = OmniReasonTransformer(dim=256, layers=3, heads=4, head_dim=64, caption_dim=256).float().eval()
        for p in model.parameters():
            torch.nn.init.normal_(p, std=0.05)
        g = torch.Generator().manual_seed(1)
        shape = (4, 8, 14)
        for with_reference in (False, True):
            conds = []
            if with_reference:
                conds.append(Condition(torch.randn(128, *shape, generator=g), role=RoleType.REF,
                                       alignment=AlignmentType.UNALIGNED))
            conds.append(Condition(torch.randn(128, *shape, generator=g), role=RoleType.SOURCE,
                                   alignment=AlignmentType.ALIGNED))
            example = build_example(torch.zeros(128, *shape), conds, text=torch.randn(1024, 256, generator=g),
                                    text_mask=torch.ones(1024), fps=24, null_ref=(8, 14),
                                    pad_to_buckets=[1008, 2704, 3696])
            batch = collate([example])
            batch.context_mask = None
            structural = dict(roles=batch.roles, role_position_ids=batch.role_position_ids,
                              alignments=batch.alignments, modality_ids=batch.modality_ids)
            with torch.inference_mode():
                full = RequestCompute(model, batch, compact_time=True)
                fast = PrefixRequestCompute(model, batch, compact_time=True, compile_backend=None)
                sigmas = FlowMatchScheduler().sigmas(6, int(batch.denoise_mask[0].sum()), 'cpu')
                target = batch.denoise_mask[0].bool()
                x = torch.randn(batch.tokens.shape, generator=g)
                for step in range(5):
                    t = sigmas[step] * batch.denoise_mask
                    for compute in (full, fast):           # the conditioned pass runs first, as in sampling
                        compute(x, t, batch.positions, batch.attention_mask, batch.context, None, None, **structural)
                    expect = full(x, t, batch.positions, batch.attention_mask, None, None, None, **structural)
                    actual = fast(x, t, batch.positions, batch.attention_mask, None, None, None, **structural)
                    error = (expect[:, target] - actual[:, target]).abs().max() / expect[:, target].abs().max()
                    self.assertLess(error.item(), 1e-5)
                    # the sampler moves only the target; the condition prefix stays clean
                    x = torch.where(target[None, :, None], x + 0.1 * torch.randn(x.shape, generator=g), x)
            self.assertEqual((fast.uncond_full, fast.uncond_cached), (1, 4))

    def test_fast_is_single_chip_and_reuse_stays_default(self):
        from omni_reason import cli
        from omni_reason.neuron.interface import validate
        self.assertEqual(cli.parser().parse_args(['--backend', 'trainium']).optimization, 'reuse')
        validate(cli.parser().parse_args(['--backend', 'trainium', '--optimization', 'fast']))
        with self.assertRaises(ValueError):
            validate(cli.parser().parse_args(['--backend', 'trainium', '--optimization', 'fast', '--chip-ids', '0,1']))
        with self.assertRaises(ValueError):
            validate(cli.parser().parse_args(['--backend', 'trainium', '--optimization', 'compiled']))


if __name__ == '__main__':
    unittest.main()
