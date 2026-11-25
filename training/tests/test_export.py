"""Training exports preserve tensors and carry component agreements."""
from pathlib import Path
import json
import tempfile
import unittest

import torch
from safetensors.torch import save_file, load_file
from omni_reason import OmniReasonTransformer
from omni_reason_training.exporting import export
from omni_reason_training.engine.common import sha, write_json


class ExportTests(unittest.TestCase):
    def test_portable_export_keeps_trained_tensors_frozen_files_and_notices(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);assets=root/'assets';run=root/'run';checkpoint=run/'state'
            model=OmniReasonTransformer(dim=64,layers=2,heads=4,head_dim=16,
                                       in_channels=16,out_channels=16,caption_dim=40)
            model.save_pretrained(assets/'transformer')
            for folder in ['vae','text_encoder','tokenizer','connectors','scheduler']:
                (assets/folder).mkdir()
                (assets/folder/'fixture.bin').write_bytes(b'unchanged frozen component')
            write_json(assets/'model_index.json',{'fixture':True})
            write_json(run/'bundle.json',{'run':'test-only'})
            write_json(run/'resources.json',{'assets':str(assets)})
            trained={k:v.detach().clone()+0.125 for k,v in model.state_dict().items()}
            weight=run/'weights/step-000000006/trained.safetensors'
            weight.parent.mkdir(parents=True);save_file(trained,weight)
            write_json(checkpoint/'complete.json',{
                'kind':'full','step':6,'updates':6,
                'binding':{'bundle_sha256':sha(run/'bundle.json')},
                'weights':{'file':weight.name,'bytes':weight.stat().st_size,'sha256':sha(weight)}})
            output=export(run,checkpoint,root/'export')
            restored=load_file(output/'transformer/diffusion_pytorch_model.safetensors')
            self.assertTrue(all(torch.equal(v,restored[k]) for k,v in trained.items()))
            receipt=json.loads((output/'export.json').read_text())
            self.assertTrue(receipt['portable'])
            self.assertEqual(len(receipt['notices']),5)
            for name,row in {**receipt['files'],**receipt['notices']}.items():
                p=output/name
                self.assertFalse(p.is_symlink())
                self.assertEqual((p.stat().st_size,sha(p)),(row['bytes'],row['sha256']))
            self.assertIn('fine-tuned',receipt['modification'])
            self.assertEqual((output/'vae/fixture.bin').read_bytes(),b'unchanged frozen component')


if __name__=='__main__':unittest.main()
