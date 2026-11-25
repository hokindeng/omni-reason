import gzip,json,sys,unittest,tempfile,hashlib
from fractions import Fraction
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline.runtime import gray,frame_window,split_for,check_timestamps,select_eligible
class ContractTests(unittest.TestCase):
 def test_primary_color_luminance(self):
  pixels=np.array([[[255,0,0],[0,255,0],[0,0,255],[255,255,255],[0,0,0]]],dtype=np.uint8)
  self.assertEqual(gray(pixels).tolist(),[[[76]*3,[150]*3,[29]*3,[255]*3,[0]*3]])
 def test_neutral_ramp_is_preserved(self):
  values=np.arange(256,dtype=np.uint8).reshape(1,256,1);rgb=np.repeat(values,3,axis=-1);np.testing.assert_array_equal(gray(rgb),rgb)
 def test_fractional_rate_windows_have_no_source_frame_overlap_or_gap(self):
  for fps in ['25','30000/1001','24000/1001']:
   last=0
   for n in range(120):
    start,count=frame_window(n*3,3,fps);self.assertEqual(start,last);self.assertLess(abs(count/float(Fraction(fps))-3),1/float(Fraction(fps))+1e-9);last=start+count
 def test_frozen_candidates_unique_and_source_disjoint_splits(self):
  rows=[json.loads(x) for x in gzip.open(ROOT/'manifests/candidates.jsonl.gz','rt')];cfg=json.loads((ROOT/'config.json').read_text());self.assertEqual(len(rows),95468);self.assertEqual([x['ordinal'] for x in rows],list(range(1,len(rows)+1)));keys={(x['source_id'],x['start_seconds']) for x in rows};self.assertEqual(len(keys),len(rows));sources={}
  for r in rows:
   self.assertEqual(r['split'],split_for(r['source_id']));sources.setdefault(r['source_id'],set()).add(r['split'])
  self.assertTrue(all(len(s)==1 for s in sources.values()));self.assertEqual(sum(x['ordinal'] in cfg['engineering_ordinals'] for x in rows),4)
 def test_validation_coverage_and_stable_selection(self):
  cfg=json.loads((ROOT/'config.json').read_text());items=json.loads((ROOT/'manifests/validation-selection.json').read_text());sources={r['id']:r for r in json.loads((ROOT/'manifests/sources.json').read_text())};rows={r['ordinal']:r for r in map(json.loads,gzip.open(ROOT/'manifests/candidates.jsonl.gz','rt'))}
  self.assertEqual([r['ordinal'] for r in items],cfg['validation_ordinals']);self.assertEqual(cfg['validation_ordinals'],sorted(set(cfg['validation_ordinals'])));self.assertEqual(len({r['source_id'] for r in items}),12);self.assertEqual({r['split'] for r in items},{'train','val','test'});self.assertEqual({r['category'] for r in items},{r['category'] for r in sources.values()})
  for r in items:
   c=rows[r['ordinal']];self.assertEqual((r['source_id'],r['start_seconds'],r['split']),(c['source_id'],c['start_seconds'],c['split']));self.assertEqual(r['category'],sources[r['source_id']]['category'])
 def test_native_timestamp_rounding_and_gaps(self):
  check_timestamps([0,33,67,100,133,167],'1/1000','30')
  check_timestamps([700,1701,2702,3703],'1/30000','30000/1001')
  for pts in ([0,33,100,133],[0,33,33,67]):
   with self.assertRaises(ValueError):check_timestamps(pts,'1/1000','30')
 def test_eligible_selection_is_digest_bound_and_keeps_original_order(self):
  rows=[{'ordinal':1},{'ordinal':2},{'ordinal':3}];config={'sources_manifest':{'sha256':'source'},'candidates_manifest':{'sha256':'candidates'}}
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'eligible.json';p.write_text(json.dumps({'source_catalog_sha256':'source','candidate_catalog_sha256':'candidates','eligible_ordinals':[3,2]}));digest=hashlib.sha256(p.read_bytes()).hexdigest()
   self.assertEqual(select_eligible(rows,rows,config,p,digest,'all'),rows[1:])
   with self.assertRaises(ValueError):select_eligible(rows,rows,config,p,'0'*64,'all')
   p.write_text(json.dumps({'source_catalog_sha256':'other','candidate_catalog_sha256':'candidates','eligible_ordinals':[2]}))
   with self.assertRaises(ValueError):select_eligible(rows,rows,config,p,hashlib.sha256(p.read_bytes()).hexdigest(),'all')
 def test_full_without_qualified_selection_is_rejected(self):
  with self.assertRaises(ValueError):select_eligible([{'ordinal':1}],[{'ordinal':1}],{},None,None,'all')
if __name__=='__main__':unittest.main()
