import sys,pathlib,unittest,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from pipeline.object_diversity import choose_from_pools
class Diversity(unittest.TestCase):
 def fixture(self,n):
  points=np.array([(x+dx,y) for x in np.linspace(25,550,n) for dx in [0,20,40] for y in [60,110,160,210,260]],float);xy=np.repeat(points[None],81,axis=0);mask=np.ones(xy.shape[:2],bool);pools=[('object-'+str(i),np.arange(i*15,(i+1)*15)) for i in range(n)];return xy,mask,pools
 def test_single_subject_never_becomes_part_variants(self):self.assertFalse(choose_from_pools(*self.fixture(1))['accepted'])
 def test_two_objects_balanced_one_sample(self):
  r=choose_from_pools(*self.fixture(2));self.assertEqual(r['variant_count'],1);self.assertEqual(sorted(r['variants'][0]['object_counts'].values()),[8,8])
 def test_four_objects_disjoint_compositions(self):
  r=choose_from_pools(*self.fixture(4));self.assertEqual(r['variant_count'],2);a,b=r['variants'];self.assertFalse(set(a['object_names'])&set(b['object_names']));self.assertTrue(r['pair_checks'][0]['passed'])
 def test_temporary_occlusion_allowed(self):
  x,m,p=self.fixture(2)
  for i in range(m.shape[1]):m[(np.arange(20)+i*3)%81,i]=False
  r=choose_from_pools(x,m,p);self.assertTrue(r['accepted']);self.assertTrue(all(v<81 for v in r['variants'][0]['per_point_visible_frames']))
 def test_clustered_layout_rejected(self):
  x,m,p=self.fixture(2);x*=.1;self.assertFalse(choose_from_pools(x,m,p)['accepted'])
if __name__=='__main__':unittest.main()
