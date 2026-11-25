"""Tests for complete Task305 population sealing."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
import unittest

from scripts.build_tartanair_inventory import validated_population_content
from scripts.seal_tartanair_population import json_bytes, write_new_or_same
from src.pipeline.population import (
    select_gate_b_cohort,
    validate_sealed_population,
)
from src.pipeline.source import (
    MIXED_CONTENT_KEYS,
    SOURCE_TARTANAIR,
    TARTANAIR_MANIFEST_SHA256,
    canonical_json,
    mixed_candidate_sort_key,
)


def sealed_population() -> dict:
    archives = []
    candidates = []
    for index in range(148):
        difficulty = "Data_easy" if index < 4 else "Data_hard"
        official_path = f"Env{index:03d}/{difficulty}/image_lcam_front.zip"
        archive_sha256 = hashlib.sha256(official_path.encode()).hexdigest()
        archive = {
            "official_path": official_path,
            "raw_receipt_path": f"/external/{index}.json",
            "raw_receipt_sha256": hashlib.sha256(
                f"receipt-{index}".encode()
            ).hexdigest(),
            "version_id": f"version-{index}",
            "bytes": index + 1,
            "sha256": archive_sha256,
            "eligible_count": 1 if index < 8 else 0,
            "excluded_count": 0,
            "privacy_evidence": {"mode": "embedded-transfer-census"},
        }
        archives.append(archive)
        if index >= 8:
            continue
        logical_id = f"Env{index:03d}/{difficulty}/P000/lcam_front"
        digest = hashlib.sha256(logical_id.encode()).hexdigest()
        content = {
            "scene_root": f"Env{index:03d}/{difficulty}/P000",
            "pose_path": "pose_lcam_front.txt",
            "pose_sha256": digest,
            "pose_format": "tartanair",
            "pose_conversion": "conversion",
            "image_directory": "image_lcam_front",
            "camera_name": "lcam_front",
            "image_width": 640,
            "image_height": 640,
            "source_frame_count": 60,
            "window_start": 0,
            "window_frame_count": 60,
            "selected_frame_paths_sha256": digest,
            "selected_frame_content_sha256": digest,
        }
        assert list(content) == MIXED_CONTENT_KEYS
        candidates.append(
            {
                "logical_id": logical_id,
                "environment": f"Env{index:03d}",
                "difficulty": difficulty,
                "archive_official_path": official_path,
                "archive_bytes": index + 1,
                "archive_sha256": archive_sha256,
                "archive_version_id": f"version-{index}",
                "content": content,
                "selected_frame_bytes": 1,
                "planar_path_length": float(index + 1),
                "planar_span": float(index + 1),
                "privacy_candidate_box_count": index,
                "privacy_technical_screen": {
                    "schema_version": (
                        "task305-tartanair-privacy-technical-screen/1"
                    ),
                    "frames_screened": 60,
                    "face_candidate_box_count": index,
                    "plate_candidate_box_count": 0,
                    "face_candidate_frame_paths": [],
                    "plate_candidate_frame_paths": [],
                    "status": "screen-complete",
                },
            }
        )
    candidates.sort(
        key=lambda row: mixed_candidate_sort_key(
            SOURCE_TARTANAIR, row["logical_id"]
        )
    )
    value = {
        "schema_version": "task305-tartanair-population-census/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "manifest_sha256": TARTANAIR_MANIFEST_SHA256,
        "archive_count": 148,
        "missing_archive_count": 0,
        "eligible_count": len(candidates),
        "excluded_count": 0,
        "privacy_screen_missing_count": 0,
        "exact_duplicate_group_count": 0,
        "detector_digest_count": 1,
        "maximum_archive_member_count": 1,
        "maximum_archive_uncompressed_bytes": 1,
        "archives": archives,
        "candidates": candidates,
        "exclusions": [],
        "privacy_screen_missing_logical_ids": [],
        "exact_duplicate_groups": [],
        "detector_sha256": ["a" * 64],
        "gate_b_cohort": select_gate_b_cohort(candidates),
        "population_sha256": "",
        "status": "PASS",
    }
    value["population_sha256"] = hashlib.sha256(
        canonical_json(value).encode("utf-8")
    ).hexdigest()
    return value


class PopulationSealTest(unittest.TestCase):
    def test_complete_population_validates(self) -> None:
        value = sealed_population()
        self.assertIs(validate_sealed_population(value), value)

    def test_sealer_file_roundtrip_preserves_population_and_inventory(self) -> None:
        original = sealed_population()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "population.json"
            payload = json_bytes(original)
            self.assertEqual(write_new_or_same(path, payload), "created")
            loaded = json.loads(path.read_bytes())
            self.assertNotEqual(list(loaded["candidates"][0]["content"]), MIXED_CONTENT_KEYS)
            self.assertIs(validate_sealed_population(loaded), loaded)
            self.assertEqual(loaded, original)
            self.assertEqual(write_new_or_same(path, payload), "verified-existing")
            for candidate in loaded["candidates"]:
                receipt = {
                    "official_path": candidate["archive_official_path"],
                    "bytes": candidate["archive_bytes"],
                    "sha256": candidate["archive_sha256"],
                    "version_id": candidate["archive_version_id"],
                }
                content = validated_population_content(
                    candidate, logical_id=candidate["logical_id"], archive_receipt=receipt,
                )
                self.assertEqual(list(content), MIXED_CONTENT_KEYS)
                self.assertEqual(content, candidate["content"])

    def test_roundtrip_rejects_missing_and_extra_content_fields(self) -> None:
        for mutation in ("missing", "extra"):
            with self.subTest(mutation=mutation):
                value = json.loads(json_bytes(sealed_population()))
                content = value["candidates"][0]["content"]
                if mutation == "missing":
                    del content["pose_sha256"]
                else:
                    content["unexpected"] = "field"
                value["population_sha256"] = ""
                value["population_sha256"] = hashlib.sha256(
                    canonical_json(value).encode("utf-8")
                ).hexdigest()
                with self.assertRaisesRegex(ValueError, "candidate binding"):
                    validate_sealed_population(value)

    def test_roundtrip_rejects_content_and_archive_drift(self) -> None:
        for field in ("pose_sha256", "archive_version_id", "archive_bytes", "archive_sha256"):
            with self.subTest(field=field):
                value = json.loads(json_bytes(sealed_population()))
                candidate = value["candidates"][0]
                if field == "pose_sha256":
                    candidate["content"][field] = "0" * 64
                    error = "digest does not match"
                else:
                    candidate[field] = 999 if field == "archive_bytes" else "drift"
                    error = "candidate binding"
                with self.assertRaisesRegex(ValueError, error):
                    validate_sealed_population(value)

    def test_inventory_binding_fails_closed_on_version_drift(self) -> None:
        candidate = sealed_population()["candidates"][0]
        receipt = {
            "official_path": candidate["archive_official_path"],
            "bytes": candidate["archive_bytes"],
            "sha256": candidate["archive_sha256"],
            "version_id": candidate["archive_version_id"],
        }
        self.assertEqual(
            validated_population_content(
                candidate,
                logical_id=candidate["logical_id"],
                archive_receipt=receipt,
            ),
            candidate["content"],
        )
        drifted_receipt = dict(receipt)
        drifted_receipt["version_id"] = "different-version"
        with self.assertRaisesRegex(ValueError, "population binding"):
            validated_population_content(
                candidate,
                logical_id=candidate["logical_id"],
                archive_receipt=drifted_receipt,
            )

    def test_privacy_candidate_count_drift_fails_closed(self) -> None:
        value = sealed_population()
        value["candidates"][0]["privacy_candidate_box_count"] += 1
        with self.assertRaisesRegex(ValueError, "candidate binding"):
            validate_sealed_population(value)

    def test_digest_drift_fails_closed(self) -> None:
        value = sealed_population()
        value["eligible_count"] += 1
        with self.assertRaisesRegex(ValueError, "incomplete or failed"):
            validate_sealed_population(value)


if __name__ == "__main__":
    unittest.main()
