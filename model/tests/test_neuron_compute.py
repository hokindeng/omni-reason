"""Tiny real-model correctness checks; no full weights or local heavy compute."""
from types import SimpleNamespace
import unittest
import torch
from omni_reason import OmniReasonTransformer, OmniReasonScheduler
from omni_reason._vendor.reason.inference.sample import sample
from omni_reason._vendor.reason.model.transformer.patchify import patch_coords
from omni_reason.neuron.compute import RequestCompute


class RequestTests(unittest.TestCase):
    @torch.inference_mode()
    def check_case(self, layout, text, padding, compact=False):
        torch.manual_seed(91)
        model = OmniReasonTransformer(dim=64, layers=2, heads=4, head_dim=16,
            in_channels=16, out_channels=16, caption_dim=40,
            ada_layout=layout, text_padding=padding).eval()
        for parameter in model.parameters(): parameter.normal_(std=0.08)
        batch = SimpleNamespace(positions=patch_coords(1,3,4,1),
            context=torch.randn(1,7,40) if text else None,
            context_mask=torch.tensor([[1,1,1,1,1,0,0]]) if text else None,
            denoise_mask=torch.tensor([[0.]*4+[1.]*8]),
            roles=torch.tensor([[0]*4+[1]*8]),role_position_ids=torch.zeros(1,12,dtype=torch.long),
            alignments=torch.zeros(1,12,dtype=torch.long),modality_ids=torch.zeros(1,12,dtype=torch.long))
        noise=torch.randn(1,12,16);mask=torch.ones(1,1,12,12,dtype=torch.bool)
        mask[:,:,:4,4:]=False
        structural={k:getattr(batch,k) for k in ['roles','role_position_ids','alignments','modality_ids']}
        args=dict(steps=5,mask=mask,context=batch.context,context_mask=batch.context_mask,
            structural=structural,cfg_scale=1.5,scheduler=OmniReasonScheduler())
        expected=sample(model,noise,batch.positions,batch.denoise_mask,**args)
        candidate=RequestCompute(model,batch,compact_time=compact)
        actual=sample(candidate,noise,batch.positions,batch.denoise_mask,**args)
        if compact: torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        else: self.assertTrue(torch.equal(actual,expected),float((actual-expected).abs().max()))
        self.assertEqual(candidate.forward_calls,10 if text else 5)
        self.assertEqual(candidate.step_preparations,5)
        # A separate request owns its positional/text state and cannot inherit it.
        candidate2=RequestCompute(model,batch)
        self.assertIsNot(candidate2.pe,candidate.pe)

    def test_split_conditioned(self): self.check_case('split',True,'tiled_registers')
    def test_packed_conditioned_mask(self): self.check_case('packed',True,'mask')
    def test_no_text(self): self.check_case('split',False,'tiled_registers')
    def test_compact_timestep_candidate(self): self.check_case('split',True,'tiled_registers',True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
