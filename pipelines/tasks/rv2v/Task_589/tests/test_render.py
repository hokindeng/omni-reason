import unittest
import numpy as np
from src.render import screen_positions,frame
class RenderTests(unittest.TestCase):
 def test_reference_has_no_future_dependence(self):
  a=np.zeros((120,4,3));a[:,2,0]=-20;a[:,3,0]=20
  b=a.copy();b[1:,:,0]+=50
  np.testing.assert_array_equal(frame(screen_positions(a),0,60),frame(screen_positions(b),0,60))
 def test_translation_invariance_and_motion_scale(self):
  a=np.zeros((120,4,3));a[1:,2,0]=10
  b=a+np.array([100,4,-90]);np.testing.assert_allclose(screen_positions(a),screen_positions(b))
  self.assertAlmostEqual(screen_positions(a)[1,0,0]-screen_positions(a)[0,0,0],8)
 def test_labels_above_grid(self):
  a=np.zeros((120,4,3));p=screen_positions(a);a[1:,2,2]=30;q=screen_positions(a)
  np.testing.assert_array_equal(frame(p,0,60)[:80],frame(q,119,60)[:80])
 def test_bad_geometry_rejected(self):
  with self.assertRaises(ValueError):screen_positions(np.zeros((119,4,3)))
if __name__=='__main__':unittest.main()
