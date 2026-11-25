"""Tests for immutable privacy-rescan evidence validation."""

from __future__ import annotations

import unittest

from scripts.materialize_tartanair_admission import build_privacy
from src.pipeline.privacy import DETECTOR_SCHEMA, SCREEN_SCHEMA
from src.pipeline.privacy_evidence import (
    PRIVACY_HUMAN_DISPOSITION,
    PRIVACY_HUMAN_REVIEW_SCHEMA,
    PRIVACY_RESCAN_SCHEMA,
    census_without_privacy_sha256,
    privacy_human_review_set,
    privacy_human_review_set_sha256,
    validate_privacy_human_review,
    validate_privacy_rescan,
)


def census() -> dict:
    return {
        "zip": {},
        "trajectory_count": 1,
        "eligible_count": 1,
        "excluded_count": 0,
        "trajectories": [
            {
                "logical_id": "Env/Data_easy/P000/lcam_front",
                "status": "eligible",
                "selected_frame_content_sha256": "a" * 64,
            }
        ],
    }


def evidence() -> dict:
    source = census()
    screen = {
        "schema_version": SCREEN_SCHEMA,
        "frames_screened": 60,
        "face_candidate_box_count": 0,
        "plate_candidate_box_count": 0,
        "face_candidate_frame_paths": [],
        "plate_candidate_frame_paths": [],
        "status": "screen-complete",
    }
    return {
        "schema_version": PRIVACY_RESCAN_SCHEMA,
        "task_id": "Task_305",
        "official_path": "Env/Data_easy/image_lcam_front.zip",
        "raw_receipt_sha256": "b" * 64,
        "raw": {
            "uri": "s3://bucket/key",
            "version_id": "version",
            "bytes": 100,
            "sha256": "c" * 64,
        },
        "privacy_detector": {"schema_version": DETECTOR_SCHEMA},
        "privacy_screens": [
            {
                "logical_id": "Env/Data_easy/P000/lcam_front",
                "privacy_technical_screen": screen,
            }
        ],
        "census_without_privacy_sha256": census_without_privacy_sha256(source),
        "range_read": {"request_count": 1, "bytes_downloaded": 50},
        "status": "PASS",
    }


def admission_candidate() -> dict:
    value = evidence()
    screen = value["privacy_screens"][0]["privacy_technical_screen"]
    return {
        "logical_id": "Env/Data_easy/P000/lcam_front",
        "archive_official_path": "Env/Data_easy/image_lcam_front.zip",
        "archive_sha256": "c" * 64,
        "archive_version_id": "version",
        "privacy_candidate_box_count": 0,
        "content": {
            "window_frame_count": 60,
            "selected_frame_paths_sha256": "d" * 64,
            "selected_frame_content_sha256": "e" * 64,
        },
        "privacy_technical_screen": screen,
    }



def privacy_population() -> dict:
    candidate = admission_candidate()
    candidate["privacy_candidate_box_count"] = 1
    candidate["privacy_technical_screen"]["face_candidate_box_count"] = 1
    candidate["privacy_technical_screen"]["face_candidate_frame_paths"] = [
        "image_lcam_front/000000_lcam_front.png"
    ]
    return {
        "population_sha256": "f" * 64,
        "candidates": [candidate],
    }


def human_review(population: dict) -> dict:
    rows = [
        {
            **binding,
            "disposition": PRIVACY_HUMAN_DISPOSITION,
            "notes": "Reviewed candidate is a synthetic texture false positive.",
        }
        for binding in privacy_human_review_set(population)
    ]
    return {
        "schema_version": PRIVACY_HUMAN_REVIEW_SCHEMA,
        "task_id": "Task_305",
        "population_sha256": population["population_sha256"],
        "reviewed_candidate_count": len(rows),
        "reviewed_candidate_frame_count": 1,
        "review_set_sha256": privacy_human_review_set_sha256(population),
        "review_bundle": {
            "public_url": "https://example.org/task305/privacy/",
            "manifest_sha256": "1" * 64,
        },
        "reviewer": "human-reviewer",
        "reviewed_at_utc": "2026-09-11T06:30:00Z",
        "candidates": rows,
        "status": "PASS",
    }


class PrivacyEvidenceTest(unittest.TestCase):
    def test_exact_bindings_validate(self) -> None:
        detector, screens = validate_privacy_rescan(
            evidence(),
            official_path="Env/Data_easy/image_lcam_front.zip",
            raw_receipt_sha256="b" * 64,
            raw_uri="s3://bucket/key",
            raw_version_id="version",
            raw_bytes=100,
            raw_sha256="c" * 64,
            census=census(),
        )
        self.assertEqual(detector["schema_version"], DETECTOR_SCHEMA)
        self.assertEqual(len(screens), 1)

    def test_admission_privacy_pass_requires_human_candidate_review(self) -> None:
        candidate = admission_candidate()
        self.assertEqual(
            build_privacy(
                candidate,
                population_sha256="f" * 64,
                human_review_reference=None,
            )["status"],
            "PASS",
        )
        candidate["privacy_candidate_box_count"] = 1
        candidate["privacy_technical_screen"]["face_candidate_box_count"] = 1
        with self.assertRaisesRegex(
            ValueError, "human disposition before PASS"
        ):
            build_privacy(
                candidate,
                population_sha256="f" * 64,
                human_review_reference=None,
            )
        result = build_privacy(
            candidate,
            population_sha256="f" * 64,
            human_review_reference={
                "record_path": "eval/review.json",
                "record_sha256": "1" * 64,
            },
        )
        self.assertEqual(result["schema_version"], "task305-tartanair-privacy/2")
        self.assertEqual(result["technical_candidate_box_count"], 1)

    def test_human_review_requires_exact_population_bindings(self) -> None:
        population = privacy_population()
        value = human_review(population)
        rows = validate_privacy_human_review(value, population=population)
        self.assertEqual(list(rows), [population["candidates"][0]["logical_id"]])

        value["candidates"][0]["archive_version_id"] = "drifted"
        with self.assertRaisesRegex(ValueError, "binding disagrees"):
            validate_privacy_human_review(value, population=population)

    def test_human_review_rejects_private_url(self) -> None:
        population = privacy_population()
        value = human_review(population)
        value["review_bundle"]["public_url"] = "https://127.0.0.1/review/"
        with self.assertRaisesRegex(ValueError, "must be public"):
            validate_privacy_human_review(value, population=population)

    def test_repeated_range_blocks_may_exceed_object_size(self) -> None:
        value = evidence()
        value["range_read"]["bytes_downloaded"] = 150
        validate_privacy_rescan(
            value,
            official_path="Env/Data_easy/image_lcam_front.zip",
            raw_receipt_sha256="b" * 64,
            raw_uri="s3://bucket/key",
            raw_version_id="version",
            raw_bytes=100,
            raw_sha256="c" * 64,
            census=census(),
        )

    def test_version_drift_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "disagrees"):
            validate_privacy_rescan(
                evidence(),
                official_path="Env/Data_easy/image_lcam_front.zip",
                raw_receipt_sha256="b" * 64,
                raw_uri="s3://bucket/key",
                raw_version_id="other",
                raw_bytes=100,
                raw_sha256="c" * 64,
                census=census(),
            )


if __name__ == "__main__":
    unittest.main()
