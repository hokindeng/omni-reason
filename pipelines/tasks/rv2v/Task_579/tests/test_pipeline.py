import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import generate_one, overlay, validate_task_sample
from scripts.audit_samples import audit


class PipelineTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'source'
        source.mkdir()
        rgb = np.full((40, 32, 48, 3), 90, dtype=np.uint8)
        rgb[:, 8:20, 10:22] = [0, 200, 0]
        masks = np.zeros((40, 32, 48), dtype=np.uint8)
        masks[5:, 8:20, 10:22] = 7
        # A distinct future mask proves the Reference cannot contain a later frame.
        masks[20:, 0:4, 0:4] = 7
        np.savez_compressed(source / 'all_masks.npz', masks)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-f','rawvideo','-s','48x32','-pix_fmt','rgb24','-r','20',
                        '-i','pipe:0','-c:v','libx264','-pix_fmt','yuv420p',str(source/'000005000000.0.mp4')],input=rgb.tobytes(),check=True)
        record={'mother_id':'000005000000','candidate_output_ordinal':1,'source_url':'https://example.test/synthetic-test',
                'ranked_annotations':[{'start_frame':0,'end_frame_exclusive':40,'fps':'20','mask_id':7}]}
        return source, record

    def test_overlay_preserves_nonmask_pixels(self):
        rgb=np.zeros((10,10,3),dtype=np.uint8)
        binary=np.zeros((10,10),bool);binary[3:5,4:6]=True
        result=overlay(rgb,binary)
        np.testing.assert_array_equal(result[~binary],rgb[~binary])
        np.testing.assert_array_equal(result[3,4], [115,0,115])

    def test_complete_pair_reference_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,record=self.fixture(root)
            result=generate_one(record,source,root/'output',root/'scratch','a'*40,'s3://test/synthetic-fixture')
            sample=root/'output'/result['sample_id'];m=validate_task_sample(sample,'a'*40)
            self.assertEqual(m['media']['target']['num_frames'],40)
            self.assertEqual(m['optional']['reference_source_frame'],5)
            self.assertEqual(m['optional']['empty_mask_frames'],5)
            audited=audit(sample,source,root/'scratch','a'*40)
            self.assertEqual(audited['status'],'PASS')
            self.assertEqual(audited['reference_source_frame'],5)
            image=np.array(Image.open(sample/'reference/object.png'))
            self.assertLess(abs(int(image[1,1,0])-int(image[1,1,1])),10)
            again=generate_one(record,source,root/'output',root/'scratch','a'*40,'s3://test/synthetic-fixture')
            self.assertEqual(again['status'],'verified-existing')
            with (sample/'input_video.mp4').open('ab') as stream:stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'Payload changed'):
                validate_task_sample(sample,'a'*40)

    def test_shape_mismatch_fails_without_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source,record=self.fixture(root)
            np.savez_compressed(source/'all_masks.npz',np.zeros((39,32,48),dtype=np.uint8))
            with self.assertRaisesRegex(ValueError,'Mask/RGB mismatch'):
                generate_one(record,source,root/'output',root/'scratch','a'*40,'s3://test/synthetic-fixture')
            self.assertEqual(list((root/'output').iterdir()),[])


if __name__=='__main__':unittest.main()
