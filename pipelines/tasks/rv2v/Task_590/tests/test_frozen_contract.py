"""Independent catalog identity and held-out group checks."""
import collections,gzip,hashlib,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class FrozenContract(unittest.TestCase):
 def setUp(self):
  self.c=json.loads((ROOT/'config.json').read_text());self.p=ROOT/self.c['candidate_manifest']['path'];self.rows=list(map(json.loads,gzip.decompress(self.p.read_bytes()).splitlines()))
 def test_manifest_identity_and_nonduplicate_ids(self):
  self.assertEqual(hashlib.sha256(self.p.read_bytes()).hexdigest(),self.c['candidate_manifest']['sha256'])
  self.assertEqual(len(self.rows),self.c['candidate_manifest']['count'])
  self.assertEqual([r['ordinal'] for r in self.rows],list(range(1,len(self.rows)+1)))
 def test_group_partitions_never_leak(self):
  groups=collections.defaultdict(set)
  for row in self.rows:groups[row.get('group_id',row['source_id'])].add(row['split'])
  self.assertTrue(all(len(x)==1 for x in groups.values()))
  self.assertEqual(set().union(*groups.values()),{'train','val','test'})
 def test_reference_has_no_future_frame(self):
  for r in self.rows:
   self.assertGreaterEqual(r['start_frame'],0);self.assertGreater(r['frame_count'],1)
   self.assertFalse(Path(r['source_id']).is_absolute());self.assertNotIn('..',Path(r['source_id']).parts)
   if self.c['task_id']==590:
    self.assertNotEqual(r['input_camera'],r['target_camera']);self.assertEqual(r['frame_count'],60)
   else:
    from fractions import Fraction
    self.assertLessEqual(abs(r['frame_count']/float(Fraction(r['fps_rational']))-3),0.021)
    self.assertEqual(len(r['source_member_sha256']),64)
 def test_representatives_cover_partitions(self):
  ids=self.c['validation_ordinals'];self.assertEqual(ids,sorted(set(ids)))
  selected=[self.rows[i-1] for i in ids];self.assertEqual({r['split'] for r in selected},{'train','val','test'})
  if self.c['task_id']==590:
   self.assertEqual(len({r['source_id'].split('/')[0] for r in selected}),10)
   coverage=json.loads((ROOT/'manifests/validation-objects.json').read_text())
   self.assertEqual({r['ordinal'] for r in coverage},set(ids))
   self.assertEqual(len({r['grasp_object_ycb_id'] for r in coverage}),10)
  else:self.assertEqual(len({r['source_id'].split('/')[1] for r in selected}),8)
if __name__=='__main__':unittest.main()
