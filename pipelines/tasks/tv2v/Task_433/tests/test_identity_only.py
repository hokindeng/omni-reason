"""Jersey values must have no effect on any visible identity or target pixel."""
import copy
import unittest
from src.pipeline.render_contract import canonicalize_window,render_target_frame,AmbiguousDisplayIdentity
from src.pipeline.config import PROMPT

class IdentityOnlyTests(unittest.TestCase):
    def source(self):
        return {0:[{'track_id':'private-A','pixel_x':800,'pixel_y':500,'role':'player','team':'left','jersey':'9'},
                   {'track_id':'private-B','pixel_x':900,'pixel_y':510,'role':'goalkeeper','team':'right','jersey':'1'}],
                1:[{'track_id':'private-A','pixel_x':805,'pixel_y':505,'role':'player','team':'left','jersey':'9'}]}
    def test_changing_or_removing_jerseys_preserves_ids_and_pixels(self):
        original=self.source();expected=canonicalize_window(original,0,2)
        for replacement in ['99',None,'0']:
            changed=copy.deepcopy(original)
            for frame in changed.values():
                for row in frame:row['jersey']=replacement
            result=canonicalize_window(changed,0,2)
            self.assertEqual(result.visible_state_sha256,expected.visible_state_sha256)
            self.assertEqual(result.display_by_source_track,expected.display_by_source_track)
            for a,b in zip(result.public_frames,expected.public_frames):
                self.assertEqual(render_target_frame(a).tobytes(),render_target_frame(b).tobytes())
                self.assertTrue(all(row['jersey'] is None and row['jersey_box_xyxy'] is None for row in a))
    def test_jerseys_cannot_resolve_an_unobservable_birth_tie(self):
        row=self.source()[0][0]
        second={**row,'track_id':'private-B','jersey':'99'}
        with self.assertRaises(AmbiguousDisplayIdentity):canonicalize_window({0:[row,second]},0,1)
    def test_absence_motion_and_identity_are_preserved(self):
        result=canonicalize_window(self.source(),0,2)
        self.assertEqual([len(f) for f in result.public_frames],[2,1])
        self.assertEqual(result.public_frames[0][0]['display_id'],result.public_frames[1][0]['display_id'])
        self.assertEqual(result.public_frames[1][0]['pixel_x'],805)
        self.assertEqual(result.public_frames[0][1]['role'],'goalkeeper')
        self.assertNotEqual(render_target_frame(result.public_frames[0]).tobytes(),render_target_frame(result.public_frames[1]).tobytes())
    def test_prompt_uses_input_timing_without_jersey_instructions(self):
        self.assertNotIn('jersey',PROMPT)
        self.assertIn("match the input's timing and player movement",PROMPT)
        self.assertNotIn('ascending jersey',PROMPT)
        self.assertNotIn('30-second',PROMPT)

    def test_internal_ids_do_not_change_overlapping_markers(self):
        from src.pipeline.render_contract import layout_frame
        rows = [dict(display_id=1,pixel_x=800,pixel_y=500,role='player',team='left'),
                dict(display_id=2,pixel_x=804,pixel_y=500,role='player',team='right')]
        expected = render_target_frame(layout_frame(rows)).tobytes()
        changed = [{**rows[0], 'display_id':98}, {**rows[1], 'display_id':3}]
        self.assertEqual(expected, render_target_frame(layout_frame(changed)).tobytes())

    def test_same_team_has_one_color_and_every_role_is_a_plain_circle(self):
        from src.pipeline.render_contract import layout_frame
        from src.pipeline.config import TEAM_FILL_RGB
        for team in ('left','right',None):
            images=[]
            for index,role in enumerate(('player','goalkeeper','referee','other'),1):
                rows=layout_frame([dict(display_id=index,pixel_x=800,pixel_y=500,role=role,team=team)])
                image=render_target_frame(rows)
                self.assertEqual(rows[0]['role_shape'],'circle')
                for y in range(496,505):
                    for x in range(796,805):self.assertEqual(image.getpixel((x,y)),TEAM_FILL_RGB[team])
                images.append(image.tobytes())
            self.assertTrue(all(p==images[0] for p in images))

if __name__=='__main__':unittest.main()
