from __future__ import annotations

import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]; REPOSITORY=ROOT.parents[2]; sys.path[:0]=[str(REPOSITORY),str(ROOT)]
from src.pipeline.config import EXEMPLAR_FRAME_1BASED, LABELS, PROMPT, TASK_ID, TASK_NAME
from src.pipeline.pipeline import Task410Pipeline, load_selection
from src.pipeline.render import _encode, decoded_pair_audit, render_pair, render_reference, target_canvas


class Task410Test(unittest.TestCase):
    def test_selection_is_coverage_backed_and_group_safe(self):
        old=json.loads((ROOT/'config'/'validation_selection.json').read_text(encoding='utf-8'))['samples']
        with tempfile.TemporaryDirectory() as name:
            manifest=Path(name)/'manifest.jsonl'; manifest.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in old),encoding='utf-8')
            samples=load_selection(ROOT/'config'/'formal_revision_selection.json', manifest)
        self.assertEqual(len(samples),8); self.assertEqual(len({x['source_lifespan_id'] for x in samples}),8)
        self.assertEqual(sum(bool(x['contains_transition']) for x in samples),6)
        transitions={value for x in samples for value in x['transitions_present']}
        self.assertTrue({'unbudded->small_bud','small_bud->large_bud','large_bud->unbudded'}<=transitions)

    def test_ids_and_prompt(self):
        pipeline=object.__new__(Task410Pipeline)
        self.assertEqual(pipeline._sample_id('task410_000015'),f'{TASK_ID}_{TASK_NAME}_000000015')
        expected='Analyze the tracked yeast mother cell across all three synchronized focal planes and use the reference examples to recognize its official state and state transitions over time. For each frame, visualize the corresponding official label as unbudded, small bud, large bud, dead, empty, or clog, while preserving the microscopy views.'
        self.assertEqual(PROMPT,expected);self.assertNotIn('deep[',PROMPT)

    def test_reference_and_decoded_render_are_deterministic(self):
        yy,xx=np.indices((60,59));vid=np.zeros((60,59,3,81),dtype=np.uint8)
        for t in range(81):
            for plane in range(3):vid[:,:,plane,t]=(xx*3+yy*5+plane*19+t*7+np.roll(xx,(t+plane)%11,axis=0))%256
        labels=[1]*20+[2]*20+[3]*20+[1]*21
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); first=root/'first.png'; second=root/'second.png'
            exemplars={code:(np.zeros((60,59,3,3),dtype=np.uint8),[code]*3,{'lifespan_id':f'x{code}','source_mat_path':f'x{code}.mat','source_split':'training'}) for code in LABELS}
            provenance=render_reference(first,exemplars); render_reference(second,exemplars)
            self.assertEqual(first.read_bytes(),second.read_bytes())
            self.assertTrue(all(x['plane_indices']==[0,1,2] and x['same_lifespan_and_frame_for_all_planes'] for x in provenance))
            render_pair(vid,labels,root/'input.mp4',root/'target.mp4')
            audit=decoded_pair_audit(root/'input.mp4',root/'target.mp4',vid,labels)
            self.assertEqual(audit['decoded_frames'],81); self.assertEqual(audit['status'],'PASS');self.assertTrue(audit['all_three_focal_planes_preserved'])

            shifted=np.concatenate((vid[:,:,:,1:],vid[:,:,:,-1:]),axis=3)
            render_pair(shifted,labels,root/'shifted-input.mp4',root/'shifted-target.mp4')
            with self.assertRaisesRegex(ValueError,'temporal identity mismatch'):
                decoded_pair_audit(root/'input.mp4',root/'shifted-target.mp4',vid,labels)

    def test_stable_and_near_duplicate_official_frames_are_valid(self):
        yy,xx=np.indices((60,59));base=((xx*2+yy*3)%41).astype(np.uint8)
        for code in (4,5,6):
            vid=np.stack([np.stack([base+plane for plane in range(3)],axis=2) for _ in range(81)],axis=3)
            # One small real source change proves stable labels do not imply a
            # motion requirement while retaining a near-duplicate sequence.
            vid[20:24,20:24,:,40]=vid[20:24,20:24,:,40]+1
            labels=[code]*81
            with tempfile.TemporaryDirectory() as name:
                root=Path(name);render_pair(vid,labels,root/'input.mp4',root/'target.mp4')
                audit=decoded_pair_audit(root/'input.mp4',root/'target.mp4',vid,labels)
                self.assertTrue(audit['stable_frame_ties_allowed'])

    def test_wrong_state_and_timeline_fail_independently(self):
        yy,xx=np.indices((60,59));vid=np.zeros((60,59,3,81),dtype=np.uint8)
        for t in range(81):
            for plane in range(3):vid[:,:,plane,t]=(xx*3+yy*5+plane*19+t*7)%256
        labels=[1]*27+[2]*27+[3]*27;wrong=list(labels);wrong[40]=3
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);render_pair(vid,labels,root/'input.mp4',root/'target.mp4')
            state_frames=root/'wrong-state-frames';state_frames.mkdir()
            for index in range(81):
                bad=target_canvas(vid[:,:,:,index],wrong,index)
                good=target_canvas(vid[:,:,:,index],labels,index)
                # Preserve the correct timeline while changing the state panel.
                bad.paste(good.crop((0,578,1280,720)),(0,578))
                bad.save(state_frames/f'{index:03d}.png')
            _encode(state_frames,root/'wrong-state.mp4')
            with self.assertRaisesRegex(ValueError,'state overlay mismatch'):
                decoded_pair_audit(root/'input.mp4',root/'wrong-state.mp4',vid,labels)

            frames=root/'wrong-timeline-frames';frames.mkdir()
            for index in range(81):
                bad=target_canvas(vid[:,:,:,index],wrong,index)
                good=target_canvas(vid[:,:,:,index],labels,index)
                # Restore CURRENT STATE and transition panel so only the
                # timeline carries the deliberately wrong official label.
                bad.paste(good.crop((996,18,1262,578)),(996,18))
                bad.save(frames/f'{index:03d}.png')
            _encode(frames,root/'wrong-timeline.mp4')
            with self.assertRaisesRegex(ValueError,'timeline overlay mismatch'):
                decoded_pair_audit(root/'input.mp4',root/'wrong-timeline.mp4',vid,labels)

    def test_structural_and_temporal_negative_cases_fail(self):
        yy,xx=np.indices((60,59));vid=np.zeros((60,59,3,81),dtype=np.uint8)
        for t in range(81):
            for plane in range(3):vid[:,:,plane,t]=(xx*3+yy*5+plane*31+t*7)%256
        labels=[1]*27+[2]*27+[3]*27
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);render_pair(vid,labels,root/'input.mp4',root/'target.mp4')

            shifted=np.concatenate((vid[:,:,:,1:],vid[:,:,:,-1:]),axis=3)
            render_pair(shifted,labels,root/'shifted-input.mp4',root/'shifted-target.mp4')
            with self.assertRaisesRegex(ValueError,'temporal identity mismatch'):
                decoded_pair_audit(root/'input.mp4',root/'shifted-target.mp4',vid,labels)

            reordered=vid[:,:,:,::-1]
            render_pair(reordered,labels,root/'reordered-input.mp4',root/'reordered-target.mp4')
            with self.assertRaisesRegex(ValueError,'temporal identity mismatch'):
                decoded_pair_audit(root/'input.mp4',root/'reordered-target.mp4',vid,labels)

            wrong_plane=vid.copy();wrong_plane[:,:,0,:]=np.roll(wrong_plane[:,:,0,:],1,axis=2)
            render_pair(wrong_plane,labels,root/'wrong-plane-input.mp4',root/'wrong-plane-target.mp4')
            with self.assertRaisesRegex(ValueError,'temporal identity mismatch'):
                decoded_pair_audit(root/'input.mp4',root/'wrong-plane-target.mp4',vid,labels)

            dropped=root/'dropped';dropped.mkdir()
            for index in range(80):target_canvas(vid[:,:,:,index],labels,index).save(dropped/f'{index:03d}.png')
            _encode(dropped,root/'dropped.mp4')
            with self.assertRaisesRegex(ValueError,'decoded alignment audit failed'):
                decoded_pair_audit(root/'input.mp4',root/'dropped.mp4',vid,labels)

            (root/'corrupt.mp4').write_bytes(b'not a video')
            with self.assertRaises(Exception):
                decoded_pair_audit(root/'input.mp4',root/'corrupt.mp4',vid,labels)

    def test_reference_control_contract_is_multi_focal(self):
        expected=[
            'fixed answer-free official multi-focal visual state exemplars',
            'each exemplar uses planes 0, 1, and 2 from one official lifespan/frame/deep[t]',
            'fixed answer-free Target Output General Template panel with placeholders only',
        ]
        source=(ROOT/'src/pipeline/pipeline.py').read_text(encoding='utf-8')
        validator=(ROOT/'core/base.py').read_text(encoding='utf-8')
        for value in expected:
            self.assertIn(value,source);self.assertIn(value,validator)

    def test_reference_contains_answer_free_target_template_panel(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'reference.png'
            exemplars={code:(np.zeros((60,59,3,3),dtype=np.uint8),[code]*3,{'lifespan_id':f'x{code}','source_mat_path':f'x{code}.mat','source_split':'training'}) for code in LABELS}
            render_reference(path,exemplars,{});image=np.asarray(Image.open(path))
            self.assertEqual(image.shape[:2],(1040,1280))
            source=(ROOT/'src/pipeline/render.py').read_text(encoding='utf-8')
            for text in ('CURRENT STATE: [STATE]','STATE CONTINUES','OR STATE TRANSITION:','[FROM] TO [TO]','STATE HISTORY','[TIMELINE]'):
                self.assertIn(text,source)
            self.assertLess(source.index("'STATE CONTINUES'"),source.index("'STATE HISTORY'",source.index("'STATE CONTINUES'")))
            self.assertNotIn('best focal plane',source.lower())

    def test_reference_teaching_exemplars_are_official_segment_interiors(self):
        self.assertEqual(EXEMPLAR_FRAME_1BASED,{2:89,3:415})
        source=(ROOT/'src/pipeline/render.py').read_text(encoding='utf-8')
        self.assertIn('configured exemplar frame is not official label',source)
        self.assertIn('boundary_distance_frames',source)


if __name__=='__main__': unittest.main()
