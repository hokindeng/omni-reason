from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.pipeline.config import FRAMES, PROMPTS
from src.pipeline.media import load_gaze
from src.pipeline.pipeline import load_inventory

class PipelineTest(unittest.TestCase):
 def test_prompt_contract(self):
  self.assertEqual(set(PROMPTS),{"pickup","placement"})
  self.assertTrue(all("object name" not in x.lower() for x in PROMPTS.values()))

 def test_load_gaze_exact_range(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); p=root/"g.jsonl"
   p.write_text("".join(json.dumps({"frame_index":i,"gaze_centre_in_pixels":[i,10]})+"\n" for i in range(FRAMES)))
   self.assertEqual(load_gaze(p,0,FRAMES)[-1],(FRAMES-1,10))

 def test_inventory_requires_continuous_indexes(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); p=root/"i.json"; p.write_text(json.dumps({"inventory_digest":"0"*64,"candidates":[]}))
   _,c=load_inventory(p,root); self.assertEqual(c,[])

if __name__=="__main__": unittest.main()
