import unittest,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline.readable_overlay import layout,render,display_action,intersects
from src.pipeline.native64 import PROMPT

class ReadableOverlay(unittest.TestCase):
    def test_current_action_and_identity_are_visible_without_proxy_metrics(self):
        frames=[np.full((720,1280,3),100,np.uint8) for _ in range(2)]
        groups=[[dict(label='volleyball block',start=1,end=1,boxes={1:(500,200,550,380)})]]
        seen=[];original=ImageDraw.ImageDraw.text
        def text(draw,xy,message,*a,**kw):seen.append(message);return original(draw,xy,message,*a,**kw)
        with patch.object(ImageDraw.ImageDraw,'text',text):outputs=render(frames,groups,1,25,[(50,210,240)])
        self.assertIn('block',seen)
        self.assertIn('P01',seen)
        self.assertFalse(any('similarity' in x or x.startswith('Actions:') or x.startswith('+') or x in ['ongoing','no label','N/A'] for x in seen))
        np.testing.assert_array_equal(outputs[1][0:500],frames[1][0:500])
        self.assertEqual(outputs[0].shape,frames[0].shape)
    def test_missing_annotations_create_no_action_badge(self):
        frames=[np.full((720,1280,3),100,np.uint8)]
        groups=[[dict(label='volleyball block',start=5,end=6,boxes={})]]
        audit=[];render(frames,groups,1,25,[(50,210,240)],audit)
        self.assertEqual(audit[0]['active_label_count'],0)
        self.assertEqual(audit[0]['badge_rects'],[])
    def test_official_action_meaning_preserved(self):
        self.assertEqual(display_action('volleyball second pass'),'second pass')
        self.assertEqual(display_action('volleyball no offensive attack'),'no offensive attack')
    def test_clustered_players_keep_labels_disjoint_and_most_footage_visible(self):
        frames=[np.full((720,1280,3),100,np.uint8) for _ in range(3)]
        groups=[[dict(label='volleyball no offensive attack',start=1,end=3,
                      boxes={f:(600+j*12,230,650+j*12,390) for f in [1,2,3]})] for j in range(8)]
        audit=[];render(frames,groups,1,25,[(50,210,240)]*6,audit)
        for frame in audit:
            self.assertEqual(len(frame['badge_rects']),8)
            self.assertLessEqual(frame['panel_height']/720,.21)
            for j,a in enumerate(frame['text_rects']):
                self.assertGreaterEqual(a[0],0);self.assertGreaterEqual(a[1],0)
                self.assertLessEqual(a[2],1280);self.assertLessEqual(a[3],720)
                self.assertFalse(any(intersects(a,b) for b in frame['text_rects'][j+1:]))
            for a in frame['badge_rects']:
                self.assertFalse(any(intersects(a,b) for b in frame['actor_boxes']))
    def test_badge_does_not_jump_while_existing_slot_remains_free(self):
        frames=[np.full((720,1280,3),100,np.uint8) for _ in range(3)]
        group=dict(label='volleyball serve',start=1,end=3,boxes={f:(400+f,200,450+f,380) for f in [1,2,3]})
        audit=[];render(frames,[[group]],1,25,[(50,210,240)],audit)
        self.assertEqual(audit[0]['badge_rects'],audit[1]['badge_rects'])
        self.assertEqual(audit[1]['badge_rects'],audit[2]['badge_rects'])

if __name__=='__main__':unittest.main()
