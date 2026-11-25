"""Tests for the exact-version privacy review bundle manifest."""

from __future__ import annotations

import hashlib
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from scripts.build_tartanair_privacy_review import (
    build_bundle_manifest,
    materialize_review_media,
    json_bytes,
    sha256_bytes,
    validate_bundle_manifest,
)
from scripts.seal_tartanair_privacy_review import (
    DECISIONS_SCHEMA,
    build_human_review,
)
from src.pipeline.privacy import SCREEN_SCHEMA
from src.pipeline.privacy_evidence import privacy_human_review_set_sha256


def population() -> dict:
    return {
        "population_sha256": "f" * 64,
        "candidates": [
            {
                "logical_id": "Env/Data_easy/P000/lcam_front",
                "archive_official_path": (
                    "Env/Data_easy/image_lcam_front.zip"
                ),
                "archive_version_id": "version",
                "archive_sha256": "a" * 64,
                "privacy_candidate_box_count": 2,
                "content": {
                    "selected_frame_content_sha256": "b" * 64,
                },
                "privacy_technical_screen": {
                    "schema_version": SCREEN_SCHEMA,
                    "frames_screened": 60,
                    "face_candidate_box_count": 1,
                    "plate_candidate_box_count": 1,
                    "face_candidate_frame_paths": [
                        "image_lcam_front/000000_lcam_front.png"
                    ],
                    "plate_candidate_frame_paths": [
                        "image_lcam_front/000001_lcam_front.png"
                    ],
                    "status": "screen-complete",
                },
            }
        ],
    }


def media() -> dict:
    return {
        "Env/Data_easy/P000/lcam_front": [
            {
                "source_frame_path": (
                    "image_lcam_front/000000_lcam_front.png"
                ),
                "face_candidate": True,
                "plate_candidate": False,
                "bytes": 10,
                "sha256": "c" * 64,
                "review_media_path": "media/00000/frame0.png",
            },
            {
                "source_frame_path": (
                    "image_lcam_front/000001_lcam_front.png"
                ),
                "face_candidate": False,
                "plate_candidate": True,
                "bytes": 11,
                "sha256": "d" * 64,
                "review_media_path": "media/00000/frame1.png",
            },
        ]
    }


class PrivacyReviewBundleTest(unittest.TestCase):
    def test_parallel_media_is_byte_identical_and_resume_rejects_drift(self) -> None:
        bindings = [
            {
                "logical_id": f"Env/Data_easy/P{index:03d}/lcam_front",
                "face_candidate_frame_paths": ["image_lcam_front/000000_lcam_front.png"],
                "plate_candidate_frame_paths": [],
            }
            for index in range(10)
        ]
        scenes = {
            binding["logical_id"]: SimpleNamespace(
                logical_id=binding["logical_id"],
                content=SimpleNamespace(window_start=0, window_frame_count=60),
            )
            for binding in bindings
        }

        class Resolver:
            def __init__(self, raw_root, cache_root, **kwargs):
                self.root = cache_root

            def resolve_tartanair_selected(self, scene):
                path = self.root / "image_lcam_front/000000_lcam_front.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(scene.logical_id.encode())
                return self.root

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "work"
            work.mkdir()
            with patch(
                "scripts.build_tartanair_privacy_review.SceneArchiveResolver", Resolver,
            ), contextlib.redirect_stdout(io.StringIO()):
                serial = materialize_review_media(
                    bindings, scenes, root / "serial", work, workers=1,
                )
                parallel = materialize_review_media(
                    bindings, scenes, root / "parallel", work, workers=8,
                )
                self.assertEqual(serial, parallel)
                self.assertEqual(list(parallel[0]), [b["logical_id"] for b in bindings])
                for relative in (root / "serial").rglob("*.png"):
                    self.assertEqual(
                        relative.read_bytes(),
                        (root / "parallel" / relative.relative_to(root / "serial")).read_bytes(),
                    )
                resumed = materialize_review_media(
                    bindings, scenes, root / "parallel", work, workers=8,
                )
                self.assertEqual(resumed[0], parallel[0])
                self.assertEqual(resumed[1:3], (0, 10))
                self.assertEqual(list(work.iterdir()), [])
                first = next((root / "parallel").rglob("*.png"))
                first.write_bytes(b"corrupted")
                with self.assertRaises(FileExistsError):
                    materialize_review_media(
                        bindings, scenes, root / "parallel", work, workers=8,
                    )
                self.assertEqual(first.read_bytes(), b"corrupted")
                self.assertEqual(list(work.iterdir()), [])

    def test_manifest_exactly_binds_flagged_frames(self) -> None:
        value = build_bundle_manifest(population(), media())
        self.assertEqual(value["reviewed_candidate_count"], 1)
        self.assertEqual(value["reviewed_candidate_frame_count"], 2)
        self.assertEqual(
            value["review_set_sha256"],
            privacy_human_review_set_sha256(population()),
        )
        self.assertEqual(value["status"], "READY_FOR_HUMAN_REVIEW")

    def test_bundle_reopens_every_media_file(self) -> None:
        population_value = population()
        media_value = media()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, row in enumerate(
                media_value["Env/Data_easy/P000/lcam_front"]
            ):
                payload = f"frame-{index}".encode("ascii")
                row["bytes"] = len(payload)
                row["sha256"] = hashlib.sha256(payload).hexdigest()
                path = root / row["review_media_path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            manifest = build_bundle_manifest(
                population_value,
                media_value,
            )
            self.assertIs(
                validate_bundle_manifest(
                    population_value,
                    manifest,
                    bundle_root=root,
                ),
                manifest,
            )

    def test_human_decisions_expand_into_bound_review(self) -> None:
        population_value = population()
        manifest = build_bundle_manifest(population_value, media())
        manifest_sha256 = sha256_bytes(json_bytes(manifest))
        decisions = {
            "schema_version": DECISIONS_SCHEMA,
            "task_id": "Task_305",
            "population_sha256": population_value["population_sha256"],
            "review_bundle_manifest_sha256": manifest_sha256,
            "public_url": "https://example.org/task305/privacy/",
            "reviewer": "human-reviewer",
            "reviewed_at_utc": "2026-09-11T07:15:00Z",
            "candidates": [
                {
                    "logical_id": "Env/Data_easy/P000/lcam_front",
                    "disposition": (
                        "PASS-no-identifiable-real-person-or-license-plate"
                    ),
                    "notes": "Synthetic false-positive detections.",
                }
            ],
            "status": "PASS",
        }
        review = build_human_review(
            population_value,
            bundle_manifest_sha256=manifest_sha256,
            decisions=decisions,
        )
        self.assertEqual(review["reviewed_candidate_count"], 1)
        self.assertEqual(review["reviewed_candidate_frame_count"], 2)

    def test_missing_candidate_media_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly cover"):
            build_bundle_manifest(population(), {})

    def test_media_classification_drift_fails_closed(self) -> None:
        value = media()
        value["Env/Data_easy/P000/lcam_front"][0]["face_candidate"] = False
        with self.assertRaisesRegex(ValueError, "record is invalid"):
            build_bundle_manifest(population(), value)


if __name__ == "__main__":
    unittest.main()
