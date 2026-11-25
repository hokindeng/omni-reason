"""Source-binding tests; synthetic commits here are fixtures, never run evidence."""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata
from src.pipeline.catalog import Candidate, trajectory_split
from src.pipeline.metadata import SOURCE_RECEIPT, build_metadata, verify_local_sources


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(SOURCE_RECEIPT.read_text())
        self.source_id = "ArchVizTinyHouseDay/Data_easy/P000"
        self.candidate = Candidate(0, self.source_id, trajectory_split(self.source_id), 0, 50)
        self.media = {
            role: {"file": f"{role}_video.mp4", "width": width, "height": 640,
                   "fps": 10.0, "num_frames": 50}
            for role, width in (("input", 1280), ("target", 640))
        }

    def build(self, candidate=None, media=None, commit="a" * 40):
        with patch("src.pipeline.metadata.resolve_clean_commit", return_value=commit), patch(
            "src.pipeline.metadata.verify_local_sources", return_value=self.receipt
        ):
            return build_metadata(repository_root=TASK_ROOT.parents[2], raw_root=Path("/unused-fixture"),
                                  candidate=candidate or self.candidate, media=media or self.media)

    def test_canonical_metadata_and_all_three_version_bindings(self):
        record = self.build()
        validate_metadata(record, expected_commit="a" * 40, require_1_2=True)
        self.assertEqual(record["source"]["uri"], self.receipt["s3_prefix"] + "image_lcam_front.zip")
        self.assertEqual(len(record["optional"]["raw_objects"]), 3)
        for bound, original in zip(record["optional"]["raw_objects"], self.receipt["objects"]):
            for key in ("version_id", "bytes", "sha256"):
                self.assertEqual(bound[key], original[key])
        upstream = record["optional"]["upstream"]
        self.assertNotEqual(upstream["frozen_revision"], upstream["raw_ingest_revision"])

    def test_fingerprint_binds_versions_not_producing_commit(self):
        first = self.build()
        self.assertEqual(first["identity"], self.build(commit="b" * 40)["identity"])
        self.receipt["objects"][1]["version_id"] = "changed-fixture-version"
        self.assertNotEqual(first["identity"], self.build()["identity"])

    def test_upstream_tampering_invalidates_fingerprint(self):
        record = self.build()
        record["optional"]["upstream"]["raw_ingest_revision"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_metadata(record, require_1_2=True)

    def test_wrong_scope_and_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            self.build(candidate=Candidate(0, "Other/Data_easy/P000", "train", 0, 50))
        with self.assertRaisesRegex(ValueError, "split"):
            self.build(candidate=Candidate(0, self.source_id, "not-a-split", 0, 50))

    def test_wrong_media_and_window_rejected(self):
        media = copy.deepcopy(self.media)
        media["input"]["num_frames"] = 49
        with self.assertRaisesRegex(ValueError, "measured"):
            self.build(media=media)
        with self.assertRaisesRegex(ValueError, "window"):
            self.build(candidate=Candidate(0, self.source_id, self.candidate.split, 0, 49))

    def test_dirty_generation_is_rejected(self):
        with patch("src.pipeline.metadata.resolve_clean_commit", side_effect=ValueError("clean worktree")):
            with self.assertRaisesRegex(ValueError, "clean worktree"):
                build_metadata(repository_root=TASK_ROOT.parents[2], raw_root=Path("/unused-fixture"),
                               candidate=self.candidate, media=self.media)

    def test_missing_or_corrupt_local_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                verify_local_sources(root)
            directory = root / "ArchVizTinyHouseDay/Data_easy"
            directory.mkdir(parents=True)
            (directory / "image_lcam_front.zip").write_bytes(b"corrupt fixture")
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_local_sources(root)

    def test_full_receipt_binds_the_candidate_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw_root = Path(temporary)
            group = "Env/Data_easy"
            objects = []
            for name in ("image_lcam_front.zip", "image_rcam_front.zip", "depth_lcam_front.zip"):
                relative = f"{group}/{name}"
                path = raw_root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = (name.encode("utf-8") + b"\n")
                path.write_bytes(payload)
                objects.append({
                    "path": relative,
                    "uri": f"s3://__OMNI_TV2V_BUCKET__/raw/{relative}",
                    "version_id": f"version-{name}",
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                })
            receipt = {
                "schema": "task538-full-raw-manifest/1",
                "upstream": {
                    "revision": self.receipt["retained_archive_upstream_revision"],
                    "raw_ingest_revision": "raw-ingest-fixture",
                },
                "archives": objects,
            }
            candidate = Candidate(0, f"{group}/P000", trajectory_split(f"{group}/P000"), 0, 50)
            with patch("src.pipeline.metadata.resolve_clean_commit", return_value="c" * 40):
                record = build_metadata(
                    repository_root=TASK_ROOT.parents[2],
                    raw_root=raw_root,
                    candidate=candidate,
                    media=self.media,
                    source_receipt=receipt,
                )
            self.assertEqual(record["source"]["sample_id"], f"{group}/P000")
            self.assertEqual(len(record["optional"]["raw_objects"]), 3)
            self.assertEqual(record["optional"]["upstream"]["raw_ingest_revision"], "raw-ingest-fixture")


if __name__ == "__main__":
    unittest.main()
