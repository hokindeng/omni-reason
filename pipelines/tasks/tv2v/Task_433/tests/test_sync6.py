"""Synchronized sliding windows retain exact source and evidence boundaries."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from tests.test_source import write_sequence
from src.pipeline.source import SourceError, parse_sequence, window_starts
from src.pipeline.contracts import validate_candidate
from src.pipeline import qualification as q
from src.pipeline.config import PROMPT, TASK_ID, TASK_NAME
from src.pipeline.context import input_count, prompt_for

class Sync6Tests(unittest.TestCase):
    def test_start_counts_and_final_boundary(self):
        self.assertEqual(list(window_starts(750,150,150)),[0,150,300,450,600])
        self.assertEqual(len(window_starts(750,150,25)),25)
        self.assertEqual(len(window_starts(750,150,1)),601)
        self.assertEqual(len(window_starts(750,150,5)),121)
        self.assertEqual(list(window_starts(750,150,37))[-1],592)
    def test_requested_count_cannot_silently_shrink(self):
        from src.pipeline.generation import _select_candidates, GenerationError
        with self.assertRaisesRegex(GenerationError, 'requested 10000 samples but only 2 candidates'):
            _select_candidates(({'ordinal':0},{'ordinal':1}),num_samples=10000,ordinals=None)
    def test_annotation_totals_respect_window_overlap(self):
        from src.pipeline.source import validate_annotation_aggregate
        validate_annotation_aggregate(100,100,150)
        validate_annotation_aggregate(100,3000,5)
        for total,stride in [(101,150),(3001,5),(1,5)]:
            source_rows=0 if total==1 else 100
            with self.assertRaises(SourceError):validate_annotation_aggregate(source_rows,total,stride)
    def test_invalid_stride_rejected(self):
        for stride in [0,-1,151,True,1.5]:
            with self.subTest(stride=stride),self.assertRaises(SourceError):window_starts(750,150,stride)
    def test_nonpartition_windows_keep_exact_intervals_and_unique_ids(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);label=write_sequence(r,'train','SNGS-001',frames=750)
            rows,_=parse_sequence(r,'train',label,check_images=False,stride_frames=25)
            self.assertEqual([v['start_frame_index'] for v in rows],list(range(0,601,25)))
            for i,v in enumerate(rows):
                v.update(ordinal=i,sample_id=f'{TASK_ID}_{TASK_NAME}_{i:09d}')
                validate_candidate(v)
                self.assertEqual(v['end_frame_index_exclusive']-v['start_frame_index'],150)
                self.assertEqual(v['first_frame'],f"train/SNGS-001/{v['start_frame_index']+1:06d}.jpg")
                self.assertEqual(v['last_frame'],f"train/SNGS-001/{v['start_frame_index']+150:06d}.jpg")
                self.assertEqual(v['split'],'train')
            self.assertEqual(len({v['logical_source_id'] for v in rows}),25)
    def window(self):
        return SimpleNamespace(candidate={'logical_source_id':'test:clip:frames-000025-000174'},
            public_frames=tuple(({'display_id':1,'jersey':'9'},) for _ in range(150)),
            frame_sha256=tuple(hashlib.sha256(str(i).encode()).hexdigest() for i in range(150)),
            input_frame_bytes=(),input_frame_relative_paths=(),context_people=())
    def record(self,w,index=149):
        return {w.candidate['logical_source_id']:{'candidate_sha256':q.candidate_sha256(w.candidate),
            'status':'PASS','inspection_note':'unit fixture, not real-data qualification',
            'jersey_evidence':[{'frame_index':index,'display_id':1,'observed_jersey':'9','frame_sha256':w.frame_sha256[min(index,149)]}]}}
    def test_sync_duration_and_prompt(self):
        w=self.window();self.assertEqual(input_count(w),150);self.assertRaisesRegex(ValueError, "UNVERIFIED_TEAM_KIT_MAPPING", prompt_for, w)
        self.assertIn("match the input's timing and player movement",PROMPT)
    def test_exact_in_window_witness_passes(self):
        w=self.window();q.require_qualified_window(w,self.record(w))
    def test_outside_witness_and_full_context_rejected(self):
        w=self.window()
        with self.assertRaisesRegex(q.QualificationError,'INVALID_WITNESS'):q.require_qualified_window(w,self.record(w,150))
        w.input_frame_bytes=(b'outside',)
        with self.assertRaisesRegex(q.QualificationError,'SYNCHRONIZED_INPUT_REQUIRED'):q.require_qualified_window(w,self.record(w))
    def test_incomplete_numbers_still_fail(self):
        w=self.window();r=self.record(w);r[w.candidate['logical_source_id']]['jersey_evidence']=[]
        with self.assertRaisesRegex(q.QualificationError,'INCOMPLETE'):q.require_qualified_window(w,r)
    def test_catalog_hash_and_30_second_policy_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'q.json';v={'policy':q.POLICY,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'windows':{}}
            p.write_text(json.dumps(v));sha=hashlib.sha256(p.read_bytes()).hexdigest();self.assertEqual(q.read_qualification(p,sha),{})
            with self.assertRaisesRegex(q.QualificationError,'DIGEST_MISMATCH'):q.read_qualification(p,'0'*64)
            v['policy']='task433-context-jersey-evidence/1';p.write_text(json.dumps(v))
            with self.assertRaisesRegex(q.QualificationError,'POLICY_OR_PROMPT'):q.read_qualification(p,hashlib.sha256(p.read_bytes()).hexdigest())

if __name__=='__main__':unittest.main()
