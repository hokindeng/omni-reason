"""Validate the actual frozen-prefix dependency before full-weight experiments."""
from types import SimpleNamespace
import unittest
import torch
from omni_reason import OmniReasonTransformer,OmniReasonScheduler
from omni_reason._vendor.reason.inference.sample import sample
from omni_reason._vendor.reason.model.transformer.patchify import patch_coords
from omni_reason.optimization import StaticPrefixRequest


class PrefixTests(unittest.TestCase):
    @torch.inference_mode()
    def run_case(self,layout,text,bounds_only=False,strict=False,unmasked_target=False):
        torch.manual_seed(357)
        model=OmniReasonTransformer(dim=64,layers=3,heads=4,head_dim=16,in_channels=16,
            out_channels=16,caption_dim=40,ada_layout=layout).eval()
        for parameter in model.parameters():parameter.normal_(std=.08)
        batch=SimpleNamespace(tokens=torch.randn(1,12,16),positions=patch_coords(1,3,4),
            context=torch.randn(1,7,40) if text else None,context_mask=None,
            denoise_mask=torch.tensor([[0.]*4+[1.]*8]),roles=torch.tensor([[1]*4+[0]*8]),
            role_position_ids=torch.zeros(1,12,dtype=torch.long),alignments=torch.zeros(1,12,dtype=torch.long),
            modality_ids=torch.zeros(1,12,dtype=torch.long),bound_min=torch.zeros(1,12,dtype=torch.long),
            bound_max=torch.tensor([[4]*4+[12]*8]))
        mask=torch.ones(1,1,12,12,dtype=torch.bool);mask[:,:,:4,4:]=False
        if strict:
            mask[:,:,:2,2:4]=False;mask[:,:,2:4,:2]=False
            batch.bound_max[:,:2]=2;batch.bound_min[:,2:4]=2
        batch.attention_mask=None if bounds_only else mask
        args=dict(steps=7,mask=batch.attention_mask,context=batch.context,context_mask=None,
            structural={k:getattr(batch,k) for k in ('roles','role_position_ids','alignments','modality_ids')},
            bounds=(batch.bound_min,batch.bound_max),cfg_scale=1.5,scheduler=OmniReasonScheduler())
        reference=sample(model,batch.tokens,batch.positions,batch.denoise_mask,**args)
        candidate=StaticPrefixRequest(model,batch,unmasked_target=unmasked_target)
        actual=sample(candidate,batch.tokens,batch.positions,batch.denoise_mask,**args)
        torch.testing.assert_close(actual,reference,atol=1e-6,rtol=1e-5)
        self.assertTrue(torch.equal(actual[:,:4],batch.tokens[:,:4]))
        self.assertEqual(candidate.forward_calls,14 if text else 7)
        self.assertEqual(candidate.step_preparations,7)
        self.assertEqual(len(candidate.prefix_kv),3)
        if unmasked_target:
            batch.attention_mask=mask.clone();batch.attention_mask[:,:,4,0]=False
            with self.assertRaisesRegex(ValueError,'every target'):StaticPrefixRequest(model,batch,unmasked_target=True)
        batch.attention_mask=mask.clone();batch.attention_mask[:,:,0,4]=True
        with self.assertRaisesRegex(ValueError,'must never attend'):StaticPrefixRequest(model,batch)

    def test_split_cfg(self):self.run_case('split',True)
    def test_packed_cfg_strict(self):self.run_case('packed',True,strict=True)
    def test_bounds_cfg(self):self.run_case('split',True,bounds_only=True)
    def test_no_text(self):self.run_case('packed',False)
    def test_unmasked_split(self):self.run_case('split',True,unmasked_target=True)
    def test_unmasked_strict_packed(self):self.run_case('packed',True,strict=True,unmasked_target=True)
    def test_unmasked_bounds(self):self.run_case('split',True,bounds_only=True,unmasked_target=True)


if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
