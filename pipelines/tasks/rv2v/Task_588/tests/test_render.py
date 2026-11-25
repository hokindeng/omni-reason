import unittest
import numpy as np
from src.render import render,RAYS,clip_near
class DecalTests(unittest.TestCase):
 def setUp(self):
  self.rgb=np.full((640,640,3),90,np.uint8);self.depth=np.divide(1.5,RAYS[...,2],out=np.full((640,640),np.nan),where=RAYS[...,2]>0);self.poly=np.array([[4,-1,1.5],[4,1,1.5],[6,1,1.5],[6,-1,1.5]])
 def test_only_visible_surface_changes(self):
  a,m=render(self.rgb,self.depth,np.zeros(3),np.eye(3),self.poly)
  self.assertGreater(m.sum(),640);np.testing.assert_array_equal(a[~m],self.rgb[~m])
 def test_foreground_hides_decal(self):
  _,m=render(self.rgb,self.depth,np.zeros(3),np.eye(3),self.poly);d=self.depth.copy();d[m]/=2
  a,m2=render(self.rgb,d,np.zeros(3),np.eye(3),self.poly);self.assertEqual(m2.sum(),0);np.testing.assert_array_equal(a,self.rgb)
 def test_camera_motion_changes_projection_not_world_anchor(self):
  poly=self.poly.copy();_,a=render(self.rgb,self.depth,np.zeros(3),np.eye(3),poly);_,b=render(self.rgb,self.depth,np.array([1,0,0]),np.eye(3),poly)
  self.assertFalse(np.array_equal(a,b));np.testing.assert_array_equal(poly,self.poly)
 def test_out_of_view_is_valid(self):
  p=self.poly.copy();p[:,0]*=-1;a,m=render(self.rgb,self.depth,np.zeros(3),np.eye(3),p);self.assertFalse(m.any());np.testing.assert_array_equal(a,self.rgb)
 def test_partial_near_plane_clipping(self):
  p=np.array([[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float);q=clip_near(p);self.assertEqual(len(q),4);self.assertTrue((q[:,0]>=.1-1e-10).all())
if __name__=='__main__':unittest.main()
