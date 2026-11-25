from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import pipeline as pipeline_module
from src.pipeline.pipeline import TaskPipeline
from src.pipeline.source import (
    POLICY_ALLOWED,
    SOURCE_DL3DV,
    SOURCE_TARTANAIR,
    ArchiveRecord,
    SceneContent,
    SceneRecord,
    SourceInventory,
)


def candidate(ordinal: int) -> SceneRecord:
    digest = f"{ordinal:064x}"
    return SceneRecord(
        ordinal=ordinal,
        batch="Data_easy",
        scene_hash=digest,
        split="train",
        archive=ArchiveRecord(
            uri=f"s3://example/archive-{ordinal}.zip",
            version_id=f"version-{ordinal}",
            bytes=ordinal + 1,
            sha256=digest,
            relative_path=Path(f"archives/tartanair_v2/archive-{ordinal}.zip"),
        ),
        content=SceneContent(
            scene_root=Path(f"Env/Data_easy/P{ordinal:03d}"),
            transforms_path=Path("pose_lcam_front.txt"),
            transforms_sha256=digest,
            image_directory=Path("image_lcam_front"),
            image_width=640,
            image_height=640,
            source_frame_count=60,
            window_start=0,
            window_frame_count=60,
            selected_frame_paths_sha256=digest,
            selected_frame_content_sha256=digest,
        ),
        source_family=SOURCE_TARTANAIR,
        logical_id=f"Env/Data_easy/P{ordinal:03d}/lcam_front",
        group_id="Env",
        policy_status=POLICY_ALLOWED,
        dataset="TartanAir V2",
        dataset_repository_revision="revision",
        admission={"status": "source-evidence-pass"},
    )


class FormalPopulationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = tuple(candidate(index) for index in range(12))
        self.ordinals = [0, 1, 2, 3, 8, 9, 10, 11]
        self.cohort_reference = {
            "status": "PASS",
            "record_path": "eval/cohort.json",
            "record_sha256": "f" * 64,
        }
        self.inventory = SourceInventory(
            source_mode="formal",
            resolution="MIXED",
            raw_s3_prefix="mixed://task305/",
            scenes=self.candidates,
            inventory_sha256="e" * 64,
            official_manifest={},
            schema_version="task305-source-inventory/2",
            source_policy={},
            selection={
                "formal_cohort_ordinals": self.ordinals,
                "cohort_record": self.cohort_reference,
            },
        )
        self.policy = {
            "gate_b": {
                "current_eligible_sample_count": 8,
                "current_eligible_ordinals": self.ordinals,
                "cohort_record": self.cohort_reference,
            },
            "sources": {
                SOURCE_TARTANAIR: {"gate_b_status": "eligible"},
                SOURCE_DL3DV: {"gate_b_status": "blocked"},
            },
        }

    def enforce(self, stage: str, eligible=None):
        verifier = Mock()
        with (
            patch.object(pipeline_module, "_verify_admission_manifest"),
            patch.object(pipeline_module, "_verify_formal_cohort_record"),
        ):
            result = pipeline_module._enforce_formal_source_admission(
                self.policy,
                self.inventory,
                self.candidates if eligible is None else eligible,
                raw_root=Path("/tmp"),
                stage=stage,
                task_root=Path("/tmp"),
                candidate_admission_verifier=verifier,
            )
        return result, verifier

    def test_validation_uses_exact_eight_review_samples(self) -> None:
        result, verifier = self.enforce("validation")
        self.assertEqual([row.ordinal for row in result], self.ordinals)
        self.assertEqual(verifier.call_count, len(self.candidates))

    def test_full_uses_complete_eligible_population(self) -> None:
        result, verifier = self.enforce("full")
        self.assertEqual(result, self.candidates)
        self.assertEqual(verifier.call_count, len(self.candidates))

    def test_formal_source_filter_cannot_shrink_full_population(self) -> None:
        with self.assertRaisesRegex(ValueError, "may not shrink"):
            self.enforce("full", self.candidates[:-1])

    def test_gate_b_must_have_exactly_eight_samples(self) -> None:
        self.policy["gate_b"]["current_eligible_sample_count"] = 7
        self.policy["gate_b"]["current_eligible_ordinals"] = self.ordinals[:-1]
        self.inventory.selection["formal_cohort_ordinals"] = self.ordinals[:-1]
        with self.assertRaisesRegex(ValueError, "exactly 8"):
            self.enforce("validation")

    def test_full_ordinal_shard_is_contiguous_and_full_only(self) -> None:
        full = TaskPipeline(
            {"stage": "full", "ordinal_start": 2, "ordinal_stop": 5}
        )
        self.assertEqual(
            [row.ordinal for row in full._selection(self.candidates)],
            [2, 3, 4],
        )
        validation = TaskPipeline(
            {"stage": "validation", "ordinal_start": 2, "ordinal_stop": 5}
        )
        with self.assertRaisesRegex(ValueError, "allowed only at full"):
            validation._selection(self.candidates)


if __name__ == "__main__":
    unittest.main()
