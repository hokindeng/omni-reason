import csv,hashlib,io,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from src.source import build_index,pairing,select
from src.archive import Parts
class Tests(unittest.TestCase):
 def row(self):return {'video_path':'./data/0317/traj_1_02/scene5_02.mp4','ref_video_path':'./data/0317/traj_1_02/scene6_02.mp4','content_video_path':'./data/0317/traj_1_03/scene5_03.mp4','caption':'ignored'}
 def test_reject_wrong_trajectory(self):
  r=self.row();r['ref_video_path']='./data/0317/traj_9_02/scene6_02.mp4'
  with self.assertRaises(ValueError):pairing(r)
 def test_reject_content_change(self):
  r=self.row();r['content_video_path']='./data/0317/traj_1_03/scene8_03.mp4'
  with self.assertRaises(ValueError):pairing(r)
 def test_reject_unsafe_member(self):
  r=self.row();r['video_path']='../../bad.mp4'
  with self.assertRaises(ValueError):pairing(r)
 def test_caption_duplicates_preserve_first_row_and_contiguous_ids(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'source.csv';r=self.row();r2={**r,'caption':'different'};r3={**r,'content_video_path':'./data/0317/traj_1_04/scene5_04.mp4'}
   with p.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows([r,r2,r3])
   with patch('src.source.inventory',return_value={'CamCloneDataset.csv':{'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}}):
    db=build_index(p,Path(d)/'index');rows=select(db,limit=2);self.assertEqual([x['id'] for x in rows],[0,1]);self.assertEqual([x['csv_row'] for x in rows],[0,2]);self.assertEqual(dict(db.execute('select key,value from meta'))['duplicate_triples'],'1');db.close()
    reused=build_index(p,Path(d)/'index');self.assertEqual(len(select(reused,limit=2)),2);reused.close()
 def test_source_hash_mismatch(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'source.csv';p.write_text('wrong')
   with patch('src.source.inventory',return_value={'CamCloneDataset.csv':{'sha256':'0'*64}}):
    with self.assertRaises(ValueError):build_index(p,Path(d)/'index')
 def test_selection_rejects_duplicates(self):
  with self.assertRaises(ValueError):select(sqlite3.connect(':memory:'),[1,1])
 def test_selection_requires_bound(self):
  with self.assertRaises(ValueError):select(sqlite3.connect(':memory:'))
 def test_archive_checks_every_part(self):
  class Client:
   def get_object(self,**kw):return {'Body':io.BytesIO({'one':b'abc','two':b'defg'}[kw['Key']])}
  parts=[{'key':k,'version_id':'v','bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()} for k,v in [('one',b'abc'),('two',b'defg')]]
  self.assertEqual(io.BufferedReader(Parts(Client(),parts)).read(),b'abcdefg')
  parts[1]['sha256']='0'*64
  with self.assertRaises(ValueError):io.BufferedReader(Parts(Client(),parts)).read()
if __name__=='__main__':unittest.main()
