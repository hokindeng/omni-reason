"""Tests for runtime verification of privacy evidence schema v2."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from src.pipeline.source import (
    POLICY_ALLOWED,
    SOURCE_TARTANAIR,
    TARTANAIR_DATA_REVISION,
    TARTANAIR_LICENSE,
    TARTANAIR_LICENSE_URL,
    TARTANAIR_SOURCE_URL,
    ArchiveRecord,
    SceneContent,
    SceneRecord,
    verify_tartanair_candidate_admission,
)


def candidate() -> SceneRecord:
    privacy_summary = {
        "status": "PASS",
        "record_path": "eval/privacy.json",
        "record_sha256": "2" * 64,
        "frames_screened": 60,
        "selected_frame_content_sha256": "b" * 64,
    }
    attribution_summary = {
        "status": "PASS",
        "record_path": "eval/attribution.json",
        "record_sha256": "3" * 64,
        "license": TARTANAIR_LICENSE,
        "license_url": TARTANAIR_LICENSE_URL,
        "source_url": TARTANAIR_SOURCE_URL,
        "modification_notice": "Task overlay added.",
        "no_endorsement_notice": "No endorsement claimed.",
        "metadata_conflict_disclosed": True,
    }
    return SceneRecord(
        ordinal=0,
        batch="Data_easy",
        scene_hash="9" * 64,
        split="train",
        archive=ArchiveRecord(
            uri="s3://__OMNI_TV2V_BUCKET__/raw/task305/archive.zip",
            version_id="raw-version",
            bytes=100,
            sha256="a" * 64,
            relative_path=Path(
                "archives/tartanair_v2/Env/Data_easy/image_lcam_front.zip"
            ),
        ),
        content=SceneContent(
            scene_root=Path("Env/Data_easy/P000"),
            transforms_path=Path("pose_lcam_front.txt"),
            transforms_sha256="8" * 64,
            image_directory=Path("image_lcam_front"),
            image_width=640,
            image_height=640,
            source_frame_count=60,
            window_start=0,
            window_frame_count=60,
            selected_frame_paths_sha256="7" * 64,
            selected_frame_content_sha256="b" * 64,
            pose_format="tartanair",
            pose_conversion="conversion",
            camera_name="lcam_front",
        ),
        source_family=SOURCE_TARTANAIR,
        logical_id="Env/Data_easy/P000/lcam_front",
        group_id="Env",
        policy_status=POLICY_ALLOWED,
        dataset="TartanAir V2",
        dataset_repository_revision=TARTANAIR_DATA_REVISION,
        admission={
            "status": "source-evidence-pass",
            "raw_receipt": {
                "record_path": "eval/raw.json",
                "record_sha256": "1" * 64,
            },
            "privacy": privacy_summary,
            "attribution": attribution_summary,
        },
    )


def raw_record(scene: SceneRecord) -> dict:
    return {
        "dataset_revision": TARTANAIR_DATA_REVISION,
        "official_manifest": {
            "raw_relative_path": "manifests/tartanair_v2/download_files.txt"
        },
        "archive": {
            "official_path": "Env/Data_easy/image_lcam_front.zip",
            "uri": scene.archive.uri,
            "version_id": scene.archive.version_id,
            "bytes": scene.archive.bytes,
            "sha256": scene.archive.sha256,
            "relative_path": scene.archive.relative_path.as_posix(),
        },
    }


def privacy_record(scene: SceneRecord) -> dict:
    return {
        "schema_version": "task305-tartanair-privacy/2",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "logical_id": scene.logical_id,
        "archive_sha256": scene.archive.sha256,
        "archive_version_id": scene.archive.version_id,
        "selected_frame_paths_sha256": (
            scene.content.selected_frame_paths_sha256
        ),
        "selected_frame_content_sha256": (
            scene.content.selected_frame_content_sha256
        ),
        "frames_screened": 60,
        "technical_candidate_box_count": 1,
        "population_sha256": "f" * 64,
        "human_review": {
            "record_path": "eval/human-review.json",
            "record_sha256": "4" * 64,
        },
        "status": "PASS",
    }


def human_record(scene: SceneRecord) -> dict:
    return {
        "schema_version": "task305-tartanair-privacy-human-review/1",
        "task_id": "Task_305",
        "population_sha256": "f" * 64,
        "reviewed_candidate_count": 1,
        "reviewed_candidate_frame_count": 1,
        "review_set_sha256": "5" * 64,
        "review_bundle": {
            "public_url": "https://example.org/task305/privacy/",
            "manifest_sha256": "6" * 64,
        },
        "reviewer": "human-reviewer",
        "reviewed_at_utc": "2026-09-11T07:00:00Z",
        "candidates": [
            {
                "logical_id": scene.logical_id,
                "archive_official_path": (
                    "Env/Data_easy/image_lcam_front.zip"
                ),
                "archive_version_id": scene.archive.version_id,
                "archive_sha256": scene.archive.sha256,
                "selected_frame_content_sha256": (
                    scene.content.selected_frame_content_sha256
                ),
                "face_candidate_box_count": 1,
                "plate_candidate_box_count": 0,
                "face_candidate_frame_paths": [
                    "image_lcam_front/000000_lcam_front.png"
                ],
                "plate_candidate_frame_paths": [],
                "disposition": (
                    "PASS-no-identifiable-real-person-or-license-plate"
                ),
                "notes": "Synthetic texture false positive.",
            }
        ],
        "status": "PASS",
    }


def attribution_record(scene: SceneRecord) -> dict:
    return {
        "schema_version": "task305-tartanair-attribution/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "logical_id": scene.logical_id,
        "archive_sha256": scene.archive.sha256,
        "source_url": TARTANAIR_SOURCE_URL,
        "license": TARTANAIR_LICENSE,
        "license_url": TARTANAIR_LICENSE_URL,
        "modification_notice": "Task overlay added.",
        "no_endorsement_notice": "No endorsement claimed.",
        "metadata_conflict_disclosed": True,
        "status": "PASS",
    }


class PrivacyV2VerifierTest(unittest.TestCase):
    def test_runtime_verifier_accepts_exact_human_binding(self) -> None:
        scene = candidate()
        raw = raw_record(scene)
        records = [
            (Path("/e/raw.json"), raw),
            (Path("/e/privacy.json"), privacy_record(scene)),
            (Path("/e/human-review.json"), human_record(scene)),
            (Path("/e/attribution.json"), attribution_record(scene)),
        ]
        with (
            patch(
                "src.pipeline.source._record_file",
                side_effect=records,
            ),
            patch(
                "src.pipeline.source.parse_tartanair_raw_receipt",
                return_value=raw,
            ),
            patch("src.pipeline.source.verify_tartanair_manifest_file"),
        ):
            result = verify_tartanair_candidate_admission(
                scene,
                task_root="/task",
                raw_root="/raw",
            )
        self.assertEqual(result["privacy"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
