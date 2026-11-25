import unittest,copy
from fractions import Fraction
from src.pipeline.pipeline import active,footer,candidates,PROMPT
class ContractTests(unittest.TestCase):
 def row(self,key,sha='a',labels=None):
  return dict(exercise='OHP',key=key,sha256=sha,frames=90,fps=30,fps_rational='30/1',r_frame_rate='30/1',duration=3,annotation_excess=0,labels=labels or {'error_elbows':[],'error_knees':[]})
 def test_half_open_boundaries(self):
  spans=[[1.0,2.0],[1.5,2.5]]
  self.assertFalse(active(spans,Fraction(29,30)))
  self.assertTrue(active(spans,Fraction(30,30)))
  self.assertTrue(active(spans,Fraction(74,30)))
  self.assertFalse(active(spans,Fraction(75,30)))
 def test_conflicting_duplicate_groups_quarantined(self):
  a=self.row('1');b=self.row('2',labels={'error_elbows':[[1,2]],'error_knees':[]})
  good,bad=candidates([b,a]);self.assertEqual(good,[]);self.assertEqual(len(bad),2)
  self.assertEqual({x['reason'] for x in bad},{'contradictory_duplicate_labels'})
 def test_duplicate_retention_deterministic(self):
  a=self.row('1');b=self.row('2');g1,b1=candidates([b,a]);g2,b2=candidates([a,b])
  self.assertEqual(g1,g2);self.assertEqual(b1,b2);self.assertEqual(g1[0]['key'],'1')
 def test_invalid_bounds_excluded(self):
  r=self.row('1');r['annotation_excess']=.1
  self.assertEqual(candidates([r])[1][0]['reason'],'annotation_out_of_bounds')
 def test_no_red_outside_active_interval(self):
  labels={'error_elbows':[[1,2]],'error_knees':[]}
  def redcount(b):return sum(b[i]>200 and b[i+1]<40 and b[i+2]<40 for i in range(0,len(b),3))
  self.assertEqual(redcount(footer('OHP',labels,29,'30/1')),0)
  self.assertGreater(redcount(footer('OHP',labels,30,'30/1')),0)
  self.assertEqual(redcount(footer('OHP',labels,60,'30/1')),0)
 def test_prompt_does_not_contain_sample_answer(self):
  self.assertNotIn('64482',PROMPT);self.assertNotIn('1.67',PROMPT)
if __name__=='__main__':unittest.main()
