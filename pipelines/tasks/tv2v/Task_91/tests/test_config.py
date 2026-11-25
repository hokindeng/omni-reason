from __future__ import annotations

import hashlib
import itertools
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import REPLACEMENT_RATIO, freeze_intervals, window_frames
from src.pipeline.pipeline import (
    _extract_archive_member,
    _materialize_source,
    load_candidates,
    load_publish_candidates,
)


class Task91ConfigTests(unittest.TestCase):
    def test_two_second_window_follows_source_fps(self) -> None:
        self.assertEqual(window_frames(60.0, 1000), 120)
        self.assertEqual(window_frames(30.0, 1000), 60)
        self.assertEqual(window_frames(12.0, 1000), 24)
        self.assertEqual(window_frames(29.97, 1000), 60)

    def test_incomplete_tail_is_rejected(self) -> None:
        self.assertEqual(window_frames(60.0, 119), 0)

    def test_layout_uses_nearest_whole_frame_to_forty_percent(self) -> None:
        for frames in (24, 58, 60, 120):
            intervals = freeze_intervals(frames)
            frozen = sum(stop - start for start, stop in intervals)
            self.assertEqual(frozen, round(frames * REPLACEMENT_RATIO))

    def test_layout_preserves_endpoints_and_is_disjoint(self) -> None:
        for frames in (24, 48, 60, 120):
            intervals = freeze_intervals(frames)
            self.assertEqual(len(intervals), 3)
            self.assertGreater(intervals[0][0], 0)
            self.assertLess(intervals[-1][1], frames)
            self.assertTrue(all(left < right for left,right in intervals))
            self.assertTrue(all(a[1] < b[0] for a,b in itertools.pairwise(intervals)))

    def test_sealed_manifest_rejects_local_path(self) -> None:
        row = {
            "dataset": "example", "split": "test", "source_id": "one",
            "source_uri": "s3://bucket/key.mp4?versionId=version",
            "sha256": "0" * 64, "correlation_unit": "one", "local_path": "source.mp4",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not contain runtime-only local_path"):
                load_candidates(manifest, root / "cache")

    def test_archive_member_extraction_supports_nested_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inner = root / "inner.zip"
            with zipfile.ZipFile(inner, "w") as archive:
                archive.writestr("video.mp4", b"canonical-member")
            outer = root / "outer.zip"
            with zipfile.ZipFile(outer, "w") as archive:
                archive.write(inner, "nested/inner.zip")
            extracted_inner = root / "extracted-inner.zip"
            extracted_video = root / "video.mp4"
            _extract_archive_member(outer, "nested/inner.zip", extracted_inner)
            _extract_archive_member(extracted_inner, "video.mp4", extracted_video)
            self.assertEqual(extracted_video.read_bytes(), b"canonical-member")

    def test_cached_archive_member_is_hash_verified_and_rebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uri = "s3://bucket/source.zip?versionId=sealed#video.mp4"
            object_id = hashlib.sha256(b"bucket//source.zip?versionId=sealed").hexdigest()
            object_path = root / "objects" / f"{object_id}.zip"
            object_path.parent.mkdir(parents=True)
            with zipfile.ZipFile(object_path, "w") as archive:
                archive.writestr("video.mp4", b"canonical-member")
            object_sha = hashlib.sha256(object_path.read_bytes()).hexdigest()
            member_sha = hashlib.sha256(b"canonical-member").hexdigest()
            member_id = hashlib.sha256(f"{object_id}#video.mp4".encode()).hexdigest()
            member_path = root / "members" / member_id / "video.mp4"
            member_path.parent.mkdir(parents=True)
            member_path.write_bytes(b"corrupt-cache")
            row = {"source_uri": uri, "object_sha256": object_sha, "member_sha256": member_sha}
            self.assertEqual(_materialize_source(row, root).read_bytes(), b"canonical-member")

    def test_publish_manifest_assigns_continuous_ids_to_accepted_windows(self) -> None:
        base = {
            "dataset": "example", "split": "test", "source_id": "one",
            "source_uri": "s3://bucket/key.mp4?versionId=version", "sha256": "0" * 64,
            "correlation_unit": "one", "capacity_audit_sha256": "a" * 64, "decision": "publish",
        }
        rows = [
            {**base, "selection_rank": 0, "start_frame": 0, "end_frame": 60},
            {**base, "selection_rank": 1, "start_frame": 120, "end_frame": 180},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "publish.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with mock.patch("src.pipeline.pipeline._materialize_source", return_value=root / "source.mp4"), mock.patch(
                "src.pipeline.pipeline.probe", return_value=SimpleNamespace(fps=30.0, frames=240)
            ):
                candidates = load_publish_candidates(manifest, root / "cache")
        self.assertEqual([candidate.index for candidate in candidates], [0, 1])
        self.assertEqual([candidate.start for candidate in candidates], [0, 120])
        self.assertEqual(
            [candidate.sample_id for candidate in candidates],
            [
                "Task_91_sparse_frame_motion_restoration_000000000",
                "Task_91_sparse_frame_motion_restoration_000000001",
            ],
        )

    def test_publish_manifest_materializes_only_selected_ranks(self) -> None:
        base = {
            "dataset": "example", "split": "test", "sha256": "0" * 64,
            "capacity_audit_sha256": "a" * 64, "decision": "publish",
        }
        rows = [
            {**base, "selection_rank": rank, "source_id": str(rank),
             "source_uri": f"s3://bucket/{rank}.mp4?versionId=v", "correlation_unit": str(rank),
             "start_frame": 0, "end_frame": 60}
            for rank in range(3)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "publish.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with mock.patch("src.pipeline.pipeline._materialize_source", return_value=root / "source.mp4") as materialize, mock.patch(
                "src.pipeline.pipeline.probe", return_value=SimpleNamespace(fps=30.0, frames=60)
            ):
                candidates = load_publish_candidates(manifest, root / "cache", {2})
        self.assertEqual([candidate.index for candidate in candidates], [2])
        self.assertEqual(materialize.call_count, 1)

    def test_publish_manifest_rejects_rank_holes_and_excluded_rows(self) -> None:
        row = {
            "dataset": "example", "split": "test", "source_id": "one",
            "source_uri": "s3://bucket/key.mp4?versionId=version", "sha256": "0" * 64,
            "correlation_unit": "one", "capacity_audit_sha256": "a" * 64,
            "selection_rank": 1, "start_frame": 0, "end_frame": 60, "decision": "exclude",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "publish.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ordered and continuous"):
                load_publish_candidates(manifest, root / "cache")


if __name__ == "__main__":
    unittest.main()
