from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_identity import (
    build_registration,
    digest_json,
    validate_registration,
    write_create_only,
)
from scripts.select_gate_b import canonical_bytes, selection_sha256, sha256_bytes
from src.pipeline import config


class Task391RunIdentityTest(unittest.TestCase):
    @staticmethod
    def _census_payload() -> bytes:
        value = {
            "schema": "task-391-reference-aware-candidate-census/1",
            "task": config.TASK_ID,
            "formal_candidate_count": 8000,
            "available_candidate_count": 800,
            "eligible_candidate_count": 8,
            "excluded_candidate_count": 792,
            "eligible_sequence_count": 8,
            "exclusions_by_reason": {"fixture": 792},
            "eligible": [
                {"candidate_ordinal": ordinal} for ordinal in range(1, 9)
            ],
        }
        return (
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    @staticmethod
    def _selection_payload(census_payload: bytes) -> bytes:
        policy = {"name": "test", "version": "1"}
        selected = [
            {
                "candidate_ordinal": ordinal,
                "sequence": f"sequence-{ordinal}",
                "primary_camera_index": (ordinal - 1) % 8,
                "reference_camera_index": ordinal % 8,
                "reference_complementarity_score": 0.2,
                "shared_visible_distractor_ycb_ids": [2, 3],
                "target_ycb_id": 5,
                "target_visual_description": "yellow squeeze bottle",
                "prompt": (
                    "Continue the scene by reaching for the yellow squeeze bottle, "
                    "grasping it, and lifting it from the table."
                ),
            }
            for ordinal in range(1, 9)
        ]
        value = {
            "schema": "task-391-gate-b-selection/1",
            "task": config.TASK_ID,
            "census_sha256": hashlib.sha256(census_payload).hexdigest(),
            "selection_policy": policy,
            "selection_policy_sha256": sha256_bytes(canonical_bytes(policy)),
            "sample_count": 8,
            "ordinals": list(range(1, 9)),
            "sequence_count": 8,
            "selected": selected,
        }
        value["selection_sha256"] = selection_sha256(value)
        return (
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    def _registration(self) -> tuple[dict, bytes, bytes]:
        census = self._census_payload()
        selection = self._selection_payload(census)
        registration = build_registration(
            census_payload=census,
            selection_payload=selection,
            producing_commit="1" * 40,
            task_tree_sha256="2" * 64,
            dependency_lock_sha256="3" * 64,
        )
        return registration, census, selection

    def test_registration_derives_run_and_prefix_from_frozen_identity(self) -> None:
        registration, census, selection = self._registration()
        self.assertEqual(
            registration["generation_run_id"],
            digest_json(registration["generation_identity"]),
        )
        self.assertEqual(
            registration["validation_prefix"],
            f"{config.VALIDATION_PREFIX}/runs/"
            f"{registration['generation_run_id']}/gate-b/",
        )
        validate_registration(
            registration,
            census_payload=census,
            selection_payload=selection,
            expected_commit="1" * 40,
        )

    def test_registration_rejects_identity_tampering(self) -> None:
        registration, census, selection = self._registration()
        tampered = copy.deepcopy(registration)
        tampered["generation_identity"]["arguments"][1] = "/tmp/other-dataset"
        with self.assertRaisesRegex(ValueError, "generation identity"):
            validate_registration(
                tampered, census_payload=census, selection_payload=selection
            )

    def test_create_only_writer_reuses_identical_bytes_and_rejects_collision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "sealed.json"
            self.assertEqual(write_create_only(destination, b"one\n"), "written")
            self.assertEqual(
                write_create_only(destination, b"one\n"), "verified-existing"
            )
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                write_create_only(destination, b"two\n")


if __name__ == "__main__":
    unittest.main()
