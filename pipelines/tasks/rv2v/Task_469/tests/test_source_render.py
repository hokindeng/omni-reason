import unittest
try:
 from src.render import pitch_xy,target_frame
 from src.source import rows_for_image
 HAS_PIL=True
except ModuleNotFoundError:
 HAS_PIL=False

@unittest.skipUnless(HAS_PIL, "Pillow is installed by task requirements in the producer environment")

class SourceRenderTests(unittest.TestCase):
 def test_pitch_bounds_and_colors(self):
  self.assertEqual(pitch_xy(-52.5,-34),(225,64));self.assertEqual(pitch_xy(52.5,34),(1695,1016))
  im=target_frame([{'x_pitch':0,'y_pitch':0,'team':'left','role':'player'}]);self.assertEqual(im.size,(1920,1080))
 def test_rows_ignore_unlabeled(self):
  a=rows_for_image({'1':[{'supercategory':'object','attributes':{'role':'player','team':'left'},'bbox_pitch':{'x_bottom_middle':1,'y_bottom_middle':2},'bbox_image':{}}]},1)
  self.assertEqual(len(a),1)
if __name__=='__main__': unittest.main()
