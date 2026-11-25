"""Offline Judge smoke checks. Uses the pinned installed runtime/core plugin."""
import hashlib
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]

class JudgeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard=patch.object(socket.socket,'connect',side_effect=AssertionError('Network forbidden in offline tests'))
        cls.guard.start()

    @classmethod
    def tearDownClass(cls):cls.guard.stop()

    def test_protocol_and_prompt_match_historical_bytes(self):
        from videoeval.protocols import load_protocol
        from videoeval.models import Config
        mode=load_protocol('gpt-as-judge')
        self.assertEqual(mode.name,'gpt-as-judge')
        self.assertEqual(Config(model='offline-fixture').protocol,'gpt-as-judge')
        instruction=mode.default_instruction().encode()
        self.assertEqual(instruction,(ROOT/'benchmark/judge/instructions.txt').read_bytes())
        self.assertEqual(hashlib.sha256(instruction).hexdigest(),'3a8a10aba9f7d14bef9401952c4c5d84cc35ca347f854862c28b7010bf41faa3')
        snapshot=mode.snapshots(Config(model='offline-fixture'))['task-cores.json'].encode()
        self.assertEqual(snapshot,(ROOT/'benchmark/judge/task-cores.json').read_bytes())
        self.assertEqual(len(json.loads(snapshot)['tasks']),340)
        legacy=load_protocol('core-only')
        self.assertEqual(legacy.default_instruction(), mode.default_instruction())
        self.assertEqual(legacy.snapshots(Config(model='offline-fixture')),mode.snapshots(Config(model='offline-fixture')))

    def test_sample_alias_and_duplicate_identity_validation(self):
        from videoeval.models import Sample,load_dataset
        from pydantic import ValidationError
        row={'task_id':'tv2v:Task_1','sample_id':'fixture','prompt':'synthetic prompt','output':'output.mp4','ground_truth':'target.mp4'}
        self.assertEqual(Sample.model_validate(row).target,'target.mp4')
        with self.assertRaises(ValidationError):Sample.model_validate(row|{'target':'different.mp4'})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'dataset.json';path.write_text(json.dumps([row,row]))
            with self.assertRaises(ValueError):load_dataset(path)
            path.write_text(json.dumps([row,row|{'task_id':'rv2v:Task_1'}]))
            self.assertEqual(len(load_dataset(path)),2)

    def test_unknown_and_failed_are_not_binary_failures(self):
        from videoeval_core.models import CoreEvaluation
        from videoeval_core.report import summarize
        from pydantic import ValidationError
        rows=[{'payload':{'task_id':'fixture'},'status':status,'attempts':1,'terminal':False,'result':{'evaluation':evaluation} if evaluation else None} for status,evaluation in [
            ('Completed',{'state':'judged','verdict':'Pass'}),
            ('Completed',{'state':'judged','verdict':'Fail'}),
            ('Completed',{'state':'insufficient_evidence','verdict':None}),
            ('Failed',None)]]
        task=summarize(rows,'core-only')['tasks']['fixture']
        self.assertEqual(task['judged'],2)
        self.assertEqual(task['pass_rate_judged'],.5)
        self.assertEqual(task['insufficient_evidence'],1)
        for state,verdict in [('judged',None),('insufficient_evidence','Fail')]:
            with self.assertRaises(ValidationError):CoreEvaluation(state=state,verdict=verdict,confidence=1,reason='fixture',evidence=[])

    def test_unapproved_pack_and_missing_core_rejected(self):
        from videoeval_core.protocol import extract_cores
        pack={'pack_id':'fixture','pack_version':'1','approval':{'state':'draft'},'tasks':{'tv2v:Task_1':{'rubric':{'task_core_zh':'synthetic'}}}}
        with self.assertRaises(ValueError):extract_cores(pack)
        pack['approval']['state']='approved'
        self.assertEqual(extract_cores(pack)['tasks'],{'tv2v:Task_1':'synthetic'})
        pack['tasks']['tv2v:Task_1']['rubric']['task_core_zh']=''
        with self.assertRaises(ValueError):extract_cores(pack)

if __name__=='__main__':unittest.main()
