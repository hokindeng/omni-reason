from pathlib import Path
import json
import tempfile
import unittest
import torch
from safetensors.torch import save_file
from omni_reason.weights import safe_open


class WeightReader(unittest.TestCase):
    def test_indexed_and_flat_weights_supply_identical_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            values={'a':torch.arange(12).reshape(3,4),'b':torch.randn(2,3)}
            save_file(values,root/'flat.safetensors')
            for name,value in values.items():save_file({name:value},root/(name+'.safetensors'))
            index=root/'model.index.json'
            index.write_text(json.dumps({'weight_map':{k:k+'.safetensors' for k in values}}))
            with safe_open(index) as sharded,safe_open(root/'flat.safetensors') as flat:
                self.assertEqual(set(sharded.keys()),set(values))
                for key in values:
                    self.assertTrue(torch.equal(sharded.get_tensor(key),flat.get_tensor(key)))
                    self.assertEqual(sharded.get_slice(key).get_shape(),list(values[key].shape))
            index.write_text(json.dumps({'weight_map':{'a':'../flat.safetensors'}}))
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                with safe_open(index):pass


if __name__=='__main__':unittest.main()
