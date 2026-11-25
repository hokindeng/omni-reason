from __future__ import annotations

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.pipeline import config
from src.pipeline.pipeline import GraspPipeline
from src.pipeline.source import Candidate, CandidateExclusion, choose_reference, prompt_for
from scripts.select_gate_b import selection_sha256, validate_selection
from scripts.generate import validate_formal_selection_result


class Task391ContractTest(unittest.TestCase):
    @staticmethod
    def _selection() -> dict:
        policy = {"name": "test", "version": "1"}
        from scripts.select_gate_b import canonical_bytes, sha256_bytes

        selected = [
            {
                "candidate_ordinal": index + 1,
                "sequence": f"sequence-{index}",
                "primary_camera_index": index % 8,
                "reference_camera_index": (index + 1) % 8,
                "reference_complementarity_score": 0.2,
                "shared_visible_distractor_ycb_ids": [2, 3],
                "target_ycb_id": 5,
                "target_visual_description": "yellow squeeze bottle",
                "prompt": (
                    "Continue the scene by reaching for the yellow squeeze bottle, "
                    "grasping it, and lifting it from the table."
                ),
            }
            for index in range(8)
        ]
        value = {
            "schema": "task-391-gate-b-selection/1",
            "task": "Task_391",
            "census_sha256": "1" * 64,
            "selection_policy": policy,
            "selection_policy_sha256": sha256_bytes(canonical_bytes(policy)),
            "sample_count": 8,
            "ordinals": list(range(1, 9)),
            "sequence_count": 8,
            "selected": selected,
        }
        value["selection_sha256"] = selection_sha256(value)
        return value

    def test_frozen_media_windows_are_strictly_sub_81(self) -> None:
        self.assertEqual(config.INPUT_FRAMES, 16)
        self.assertEqual(config.REFERENCE_FRAMES, 16)
        self.assertEqual(config.TARGET_FRAMES, 56)
        self.assertEqual(config.TARGET_START_FRAME, config.INPUT_FRAMES)
        self.assertLess(config.INPUT_FRAMES, 81)
        self.assertLess(config.REFERENCE_FRAMES, 81)
        self.assertLess(config.TARGET_FRAMES, 81)
        self.assertEqual(config.INPUT_FRAMES + config.TARGET_FRAMES, 72)
        self.assertEqual(config.REFERENCE_PATH, "reference/alternate_view.mp4")

    def test_prompt_is_natural_visual_language_without_position(self) -> None:
        visibility = SimpleNamespace(
            target_visual_description="yellow squeeze bottle"
        )
        prompt = prompt_for(visibility)
        self.assertEqual(
            prompt,
            "Continue the scene by reaching for the yellow squeeze bottle, "
            "grasping it, and lifting it from the table.",
        )
        for forbidden in ("left", "right", "upper", "lower", "center", "image"):
            self.assertNotIn(forbidden, prompt.lower())

    def test_model_visible_descriptions_avoid_catalog_names(self) -> None:
        self.assertEqual(set(config.YCB_VISUAL_DESCRIPTIONS), set(config.YCB_NAMES))
        for object_id, description in config.YCB_VISUAL_DESCRIPTIONS.items():
            self.assertNotEqual(description, config.YCB_NAMES[object_id])
        self.assertNotIn("master chef can", config.YCB_VISUAL_DESCRIPTIONS.values())
        self.assertNotIn("cracker box", config.YCB_VISUAL_DESCRIPTIONS.values())

    def test_reference_uses_most_complementary_qualified_camera(self) -> None:
        primary = Candidate(
            ordinal=1,
            subject=config.SUBJECTS[0],
            sequence="sequence",
            sequence_index=0,
            camera_serial=config.SERIALS[0],
            camera_index=0,
            sequence_root=Path("/dataset/sequence"),
        )
        plan = SimpleNamespace(target_ycb_id=1)
        primary_visibility = SimpleNamespace(
            visible_distractor_ids=(2, 3),
            object_centroids=((1, 0.1, 0.1), (2, 0.2, 0.2), (3, 0.3, 0.3)),
        )

        def visibility_for(candidate: Candidate, unused_plan: object) -> object:
            if candidate.camera_index not in (1, 2):
                raise CandidateExclusion("not-qualified")
            offset = 0.10 if candidate.camera_index == 1 else 0.30
            return SimpleNamespace(
                visible_distractor_ids=(2, 3),
                object_centroids=(
                    (1, 0.1 + offset, 0.1),
                    (2, 0.2 + offset, 0.2),
                    (3, 0.3 + offset, 0.3),
                ),
            )

        result = choose_reference(
            primary, plan, primary_visibility, visibility_for
        )
        self.assertEqual(result.candidate.camera_index, 2)
        self.assertEqual(result.shared_distractor_ids, (2, 3))
        self.assertAlmostEqual(result.complementarity_score, 0.30)

    def test_motion_stratum_records_both_cameras(self) -> None:
        candidate = SimpleNamespace(camera_index=0)
        plan = SimpleNamespace(target_ycb_id=5, max_target_displacement_m=0.20)
        reference = SimpleNamespace(candidate=SimpleNamespace(camera_index=6))
        self.assertEqual(
            GraspPipeline._risk_stratum(candidate, plan, reference),
            "yellow squeeze bottle | primary-camera-0 | "
            "reference-camera-6 | moderate-lift",
        )

    def test_gate_b_selection_is_digest_bound_and_sequence_unique(self) -> None:
        value = self._selection()
        validate_selection(value)
        duplicate = copy.deepcopy(value)
        duplicate["selected"][1]["sequence"] = duplicate["selected"][0]["sequence"]
        duplicate["selection_sha256"] = selection_sha256(duplicate)
        with self.assertRaisesRegex(ValueError, "different sequences"):
            validate_selection(duplicate)

    def test_gate_b_selection_rejects_position_language(self) -> None:
        value = self._selection()
        value["selected"][0]["prompt"] += " Choose the one on the left."
        value["selection_sha256"] = selection_sha256(value)
        with self.assertRaisesRegex(ValueError, "Gate B Prompt"):
            validate_selection(value)

    def test_formal_generation_must_match_every_selection_field(self) -> None:
        selection = self._selection()
        samples = []
        fields = (
            "candidate_ordinal",
            "sequence",
            "primary_camera_index",
            "reference_camera_index",
            "reference_complementarity_score",
            "shared_visible_distractor_ycb_ids",
            "target_ycb_id",
            "target_visual_description",
            "prompt",
        )
        for selected in selection["selected"]:
            sample = {field: selected.get(field) for field in fields}
            samples.append(sample)
        result = {"samples": samples, "excluded_count": 0}
        validate_formal_selection_result(result, selection)
        result["samples"][0]["reference_camera_index"] = 7
        with self.assertRaisesRegex(ValueError, "reference_camera_index"):
            validate_formal_selection_result(result, selection)


if __name__ == "__main__":
    unittest.main()
