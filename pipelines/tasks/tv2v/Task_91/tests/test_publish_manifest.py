from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.publish_manifest import build_publish_rows, write_publish_manifest


class PublishManifestTests(unittest.TestCase):
    def test_build_filters_exclusions_sorts_and_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            sources = root / "sources.jsonl"
            exclusions = root / "exclusions.jsonl"
            audit = root / "audit.json"
            output = root / "publish.jsonl"
            uri_a = "s3://bucket/a.mp4?versionId=one"
            uri_b = "s3://bucket/b.mp4?versionId=two"
            candidate_rows = [
                {"status": "accepted", "dataset": "B", "split": "full", "source_id": "b", "source_uri": uri_b, "correlation_unit": "b", "start_frame": 60, "end_frame": 120},
                {"status": "accepted", "dataset": "A", "split": "full", "source_id": "a", "source_uri": uri_a, "correlation_unit": "a", "start_frame": 0, "end_frame": 60},
                {"status": "accepted", "dataset": "B", "split": "full", "source_id": "b", "source_uri": uri_b, "correlation_unit": "b", "start_frame": 0, "end_frame": 60},
            ]
            candidates.write_text("".join(json.dumps(row) + "\n" for row in candidate_rows), encoding="utf-8")
            sources.write_text(
                json.dumps({"source_uri": uri_a, "sha256": "a" * 64}) + "\n" +
                json.dumps({"source_uri": uri_b, "sha256": "b" * 64}) + "\n",
                encoding="utf-8",
            )
            exclusions.write_text(json.dumps({"source_uri": uri_b, "start_frame": 0, "end_frame": 60}) + "\n", encoding="utf-8")
            audit.write_bytes(b"{}\n")
            rows = build_publish_rows([candidates], [sources], [exclusions], audit, 2)
            digest = write_publish_manifest(rows, output)
            self.assertEqual([row["selection_rank"] for row in rows], [0, 1])
            self.assertEqual([row["source_uri"] for row in rows], [uri_a, uri_b])
            self.assertEqual(rows[0]["capacity_audit_sha256"], hashlib.sha256(b"{}\n").hexdigest())
            self.assertEqual(digest, hashlib.sha256(output.read_bytes()).hexdigest())

    def test_missing_source_binding_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            sources = root / "sources.jsonl"
            audit = root / "audit.json"
            candidates.write_text(json.dumps({"status": "accepted", "dataset": "A", "split": "full", "source_id": "a", "source_uri": "s3://bucket/a?versionId=one", "correlation_unit": "a", "start_frame": 0, "end_frame": 60}) + "\n", encoding="utf-8")
            sources.write_text("", encoding="utf-8")
            audit.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks sealed source binding"):
                build_publish_rows([candidates], [sources], [], audit, 1)

    def test_legacy_candidate_is_joined_to_unique_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            candidate_sources = root / "candidate-sources.jsonl"
            sources = root / "sources.jsonl"
            audit = root / "audit.json"
            uri = "s3://bucket/a.mp4?versionId=one"
            candidates.write_text(json.dumps({"status": "accepted", "source_id": "a", "correlation_unit": "a", "start_frame": 0, "end_frame": 60}) + "\n", encoding="utf-8")
            candidate_sources.write_text(json.dumps({"dataset": "A", "split": "full", "source_id": "a", "source_uri": uri, "correlation_unit": "a"}) + "\n", encoding="utf-8")
            sources.write_text(json.dumps({"source_uri": uri, "sha256": "a" * 64}) + "\n", encoding="utf-8")
            audit.write_text("{}\n", encoding="utf-8")
            rows = build_publish_rows([candidates], [sources], [], audit, 1, [candidate_sources])
            self.assertEqual(rows[0]["source_uri"], uri)
            self.assertEqual(rows[0]["dataset"], "A")

    def test_legacy_candidate_without_source_metadata_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            sources = root / "sources.jsonl"
            audit = root / "audit.json"
            candidates.write_text(json.dumps({"status": "accepted", "source_id": "a", "correlation_unit": "a", "start_frame": 0, "end_frame": 60}) + "\n", encoding="utf-8")
            sources.write_text("", encoding="utf-8")
            audit.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks candidate-source metadata"):
                build_publish_rows([candidates], [sources], [], audit, 1)

    def test_nus_archive_basename_is_canonicalized_to_split_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = root / "candidates.jsonl"
            sources = root / "sources.jsonl"
            audit = root / "audit.json"
            uri = "s3://bucket/Crowd.zip?versionId=one#0.avi"
            row = {"status": "accepted", "dataset": "NUS", "split": "Crowd", "source_id": "0.avi", "source_uri": uri, "correlation_unit": "0.avi", "start_frame": 0, "end_frame": 50}
            candidates.write_text(json.dumps(row) + "\n", encoding="utf-8")
            sources.write_text(json.dumps({**row, "object_sha256": "a" * 64, "member_sha256": "b" * 64}) + "\n", encoding="utf-8")
            audit.write_text("{}\n", encoding="utf-8")
            rows = build_publish_rows([candidates], [sources], [], audit, 1)
            self.assertEqual(rows[0]["source_uri"], "s3://bucket/Crowd.zip?versionId=one#Crowd/0.avi")


if __name__ == "__main__":
    unittest.main()
