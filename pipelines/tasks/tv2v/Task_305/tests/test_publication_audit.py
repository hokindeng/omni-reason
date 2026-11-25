"""Regression tests for explicit-scope engineering publication admission."""
import copy
import unittest
from pathlib import Path
from unittest.mock import patch
from test_privacy_v2_verifier import candidate, raw_record, privacy_record, attribution_record
from src.pipeline.source import verify_tartanair_candidate_admission
from src.pipeline.publication_evidence import validate_publication_audit

class PublicationAuditTests(unittest.TestCase):
    def setUp(self):
        self.scene = candidate()
        v2 = privacy_record(self.scene)
        self.privacy = {("engineering_audit" if k == "human_review" else k): v for k,v in v2.items()}
        self.privacy["schema_version"] = "task305-tartanair-privacy/3"
        self.grant = {
            "schema_version":"task305-public-display-scope/1", "task_id":"Task_305",
            "decision_owner":"Task Owner", "basis":"user-supplied-repository-standing-instruction",
            "allowed_content":["raw-derived","people","faces","license-plates"],
            "excluded_content":["credentials","login-state"], "status":"AUTHORIZED",
        }
        binding = {k:self.privacy[k] for k in ("logical_id","archive_sha256","archive_version_id",
            "selected_frame_paths_sha256","selected_frame_content_sha256","frames_screened",
            "technical_candidate_box_count")}
        self.audit = {
            "schema_version":"task305-agent-publication-audit/1", "task_id":"Task_305",
            "actor_role":"owner-agent", "human_review_claimed":False,
            "disposition":"public-display-authorized-with-detector-candidates-retained",
            "detector_candidates_adjudicated":False, "status":"PASS",
            "candidates":[binding], "candidate_count":1, "frames_screened":60,
            "technical_candidate_box_count":1, "population_sha256":"f"*64,
            "publication_authorization":{"record_path":"eval/grant.json","record_sha256":"e"*64},
        }
    def verify(self):
        raw=raw_record(self.scene)
        records=[(Path("/e/raw.json"),raw),(Path("/e/privacy.json"),self.privacy),
                 (Path("/e/audit.json"),self.audit),(Path("/e/grant.json"),self.grant),
                 (Path("/e/attribution.json"),attribution_record(self.scene))]
        with patch("src.pipeline.source._record_file",side_effect=records), \
             patch("src.pipeline.source.parse_tartanair_raw_receipt",return_value=raw), \
             patch("src.pipeline.source.verify_tartanair_manifest_file"):
            return verify_tartanair_candidate_admission(self.scene,task_root="/task",raw_root="/raw")
    def test_runtime_accepts_retained_detections_under_explicit_scope(self):
        self.assertEqual(self.verify()["privacy"]["status"],"PASS")
        self.assertNotIn("human_review",self.privacy)
    def test_rejects_invented_human_pass(self):
        self.audit["human_review_claimed"]=True
        with self.assertRaises(ValueError): self.verify()
    def test_rejects_different_population(self):
        self.audit["population_sha256"]="d"*64
        with self.assertRaises(ValueError): self.verify()
    def test_rejects_different_frame_bytes(self):
        self.audit["candidates"][0]["selected_frame_content_sha256"]="d"*64
        with self.assertRaises(ValueError): self.verify()
    def test_rejects_different_archive_version(self):
        self.audit["candidates"][0]["archive_version_id"]="other"
        with self.assertRaises(ValueError): self.verify()
    def test_requires_explicit_publication_scope(self):
        self.grant["allowed_content"]=[]
        with self.assertRaises(ValueError): self.verify()
    def test_rejects_missing_credential_exclusion(self):
        self.grant["excluded_content"]=[]
        with self.assertRaises(ValueError): self.verify()
    def test_rejects_duplicate_or_incomplete_population(self):
        self.audit["candidates"].append(copy.deepcopy(self.audit["candidates"][0]))
        with self.assertRaises(ValueError): validate_publication_audit(self.audit)
    def test_rejects_screen_count_tampering(self):
        self.audit["frames_screened"]=59
        with self.assertRaises(ValueError): self.verify()
