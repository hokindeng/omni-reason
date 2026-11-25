"""A representation-aware Input check must still reject changed source content."""
from pathlib import Path
import unittest,tempfile,shutil
import numpy as np
from PIL import Image
from src.pipeline import generation as g
from src.pipeline import source as s
from src.pipeline.rendering import SIZE,WINDOW_FRAMES
@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'locked codec required')
class InputOracleTests(unittest.TestCase):
 def test_chroma_subsampling_is_accepted_but_source_substitution_is_rejected(self):
  pixels=np.zeros((SIZE[1],SIZE[0],3),dtype=np.uint8)
  pixels[:,::2]=[255,0,0];pixels[:,1::2]=[0,0,255]
  original=Image.fromarray(pixels);changed=Image.new('RGB',SIZE,(0,255,0))
  try:
   with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'input.mp4';g.encode_video([original]*WINDOW_FRAMES,p)
    report=g.validate_video(p,[original]*WINDOW_FRAMES,role='input')
    self.assertLess(report['minimum_psnr_db'],32)
    self.assertEqual(report['pixel_oracle'],'exact_source_yuv420_roundtrip')
    with self.assertRaises(s.SourceError):g.validate_video(p,[changed]*WINDOW_FRAMES,role='input')
  finally:original.close();changed.close()
if __name__=='__main__':unittest.main()
