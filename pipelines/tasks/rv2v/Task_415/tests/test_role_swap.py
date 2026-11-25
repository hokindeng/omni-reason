from __future__ import annotations
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.audit_role_swap import audit_pair
from src.pipeline.contract import media_role_bindings


class RoleSwapAuditTests(unittest.TestCase):
    def pair(self, root):
        old,new=Path(root)/'old',Path(root)/'new'
        old.mkdir();new.mkdir()
        prior={'sample_id':'same','source':{'sample_id':'same-source'},'optional':{
            'source_identity':{'uuid':'same'},'clock_and_alignment':{'rows':[123]},
            'measured_depth':{'raw_frame_sha256_bijection':['measured']},'coverage':{'strata':['same']},
            'render_contract':{k:'unchanged' for k in ('depth','event_render','event_interval','rgb_join','frame_count')}}}
        current=copy.deepcopy(prior)
        current['optional']['media_roles']=media_role_bindings()
        (old/'metadata.json').write_text(json.dumps(prior))
        (new/'metadata.json').write_text(json.dumps(current))
        def digest(path):
            relative=path.relative_to(new if path.is_relative_to(new) else old).as_posix()
            if relative=='target_video.mp4':return 'measured-depth'
            if path.is_relative_to(new):return {'input_video.mp4':'real-rgb','reference/reference_video.mp4':'real-events'}[relative]
            return {'input_video.mp4':'real-events','reference/reference_video.mp4':'real-rgb'}[relative]
        return new,old,current,digest

    def test_audit_proves_three_exact_byte_mappings(self):
        with tempfile.TemporaryDirectory() as root:
            new,old,_,digest=self.pair(root)
            with patch('scripts.audit_role_swap.validate_sample_directory'),patch('scripts.audit_role_swap.sha256_file',side_effect=digest):
                result=audit_pair(new,old,'a'*40,'b'*40)
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(len(result['media_bijection']),3)
            self.assertTrue(result['source_indices_timestamps_and_depth_unchanged'])

    def test_audit_rejects_changed_timestamps_or_wrong_media(self):
        with tempfile.TemporaryDirectory() as root:
            new,old,current,digest=self.pair(root)
            current['optional']['clock_and_alignment']['rows']=[124]
            (new/'metadata.json').write_text(json.dumps(current))
            with patch('scripts.audit_role_swap.validate_sample_directory'),patch('scripts.audit_role_swap.sha256_file',side_effect=digest):
                with self.assertRaisesRegex(ValueError,'provenance'):
                    audit_pair(new,old,'a'*40,'b'*40)
            current['optional']['clock_and_alignment']['rows']=[123]
            (new/'metadata.json').write_text(json.dumps(current))
            def wrong(path):return 'wrong-input' if path==new/'input_video.mp4' else digest(path)
            with patch('scripts.audit_role_swap.validate_sample_directory'),patch('scripts.audit_role_swap.sha256_file',side_effect=wrong):
                with self.assertRaisesRegex(ValueError,'byte mismatch'):
                    audit_pair(new,old,'a'*40,'b'*40)

if __name__=='__main__':unittest.main()
