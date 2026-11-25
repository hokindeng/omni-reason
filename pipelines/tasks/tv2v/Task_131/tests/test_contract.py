from __future__ import annotations

import json
import copy
import sys
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    MAXIMUM_TARGET_OUTPUT_FRAMES,
    ROBOTWIN_TASKS,
)
from src.pipeline.models import ArmPhaseLandmarks  # noqa: E402
from src.pipeline.prompting import (  # noqa: E402
    HUMAN_REWRITE_FAMILIES,
    build_prompt,
)
from src.pipeline.selection import (  # noqa: E402
    derive_arm_phases,
    derive_split,
    prompt_for,
    screen_instruction,
    target_length_rejection,
)
from src.pipeline.validation_store import ValidationStore  # noqa: E402
from src.pipeline.visual import (  # noqa: E402
    ANALYSIS_HEIGHT,
    ANALYSIS_WIDTH,
    analyze_frames,
)
from scripts.generate import validate_provisional_scope  # noqa: E402
from scripts.build_gate_a_review import build_page  # noqa: E402


class SelectionTest(unittest.TestCase):
    def test_prompt_normalization(self) -> None:
        self.assertEqual(
            prompt_for("  Place   the stapler on the Gray mat. "),
            "Continue the observed robot manipulation: Place the stapler on the Gray mat.",
        )

    def test_scope_screen(self) -> None:
        for instruction in (
            "Use the left arm to place the stapler on the Gray mat",
            "Use the hammer to strike the block",
            "Hand over the cup using both arms",
            "Pick up both the plastic bottle and the red bottle together",
            "Position the seal with engraved top on Yellow, apply pressure",
        ):
            self.assertIsNone(screen_instruction(instruction))
        self.assertEqual(screen_instruction("   "), "empty_instruction")

    def test_action_split(self) -> None:
        actions = [[0.0] * 14 for _ in range(80)]
        for index in range(3, len(actions)):
            actions[index][0] = 0.03
        for index in range(52, len(actions)):
            actions[index][6] = -0.2
        split = derive_split(
            actions,
            episode_length=len(actions),
            visual_motion_onset_frame=20,
            visual_motion_peak_ratio=0.04,
            robotwin_task="adjust_bottle",
        )
        self.assertEqual(split.active_arm, "left")
        self.assertEqual(split.motion_onset_frame, 3)
        self.assertEqual(split.gripper_close_frame, 52)
        self.assertEqual(split.visual_motion_onset_frame, 20)
        self.assertEqual(split.split_source_frame, 30)
        self.assertEqual(split.visible_context_frames, 10)
        self.assertEqual(split.arm_phases.left_close_frame, 52)

    def test_full_multi_step_target_is_not_truncated_at_300_frames(self) -> None:
        actions = [[0.0] * 14 for _ in range(500)]
        for index in range(3, len(actions)):
            actions[index][0] = 0.03
        split = derive_split(
            actions,
            episode_length=len(actions),
            visual_motion_onset_frame=20,
            visual_motion_peak_ratio=0.04,
            robotwin_task="blocks_ranking_size",
        )
        self.assertEqual(MAXIMUM_TARGET_OUTPUT_FRAMES, 1080)
        self.assertEqual(split.split_source_frame, 30)
        self.assertEqual(target_length_rejection(500, 30), (None, 470))

    def test_hanging_mug_split_starts_after_left_arm_setup(self) -> None:
        actions = [[0.0] * 14 for _ in range(350)]
        for index in range(3, len(actions)):
            actions[index][0] = 0.03
            actions[index][7] = 0.03
        for index in range(49, 127):
            actions[index][6] = -0.2
        for index in range(205, 316):
            actions[index][13] = -0.2
        split = derive_split(
            actions,
            episode_length=len(actions),
            visual_motion_onset_frame=8,
            visual_motion_peak_ratio=0.04,
            robotwin_task="hanging_mug",
        )
        self.assertEqual(split.arm_phases.left_release_frame, 127)
        self.assertEqual(split.split_source_frame, 137)

    def test_lift_pot_requires_longer_visible_context(self) -> None:
        actions = [[0.0] * 14 for _ in range(119)]
        for index in range(3, len(actions)):
            actions[index][0] = 0.03
            actions[index][7] = 0.03
            actions[index][6] = -0.2
            actions[index][13] = -0.2
        split = derive_split(
            actions,
            episode_length=len(actions),
            visual_motion_onset_frame=34,
            visual_motion_peak_ratio=0.04,
            robotwin_task="lift_pot",
        )
        self.assertEqual(split.split_source_frame, 59)

    def test_arm_phase_landmarks(self) -> None:
        actions = [[0.0] * 14 for _ in range(80)]
        for index in range(10, 35):
            actions[index][6] = -0.2
        for index in range(20, 60):
            actions[index][13] = -0.2
        phases = derive_arm_phases(actions)
        self.assertEqual(phases.left_close_frame, 10)
        self.assertEqual(phases.left_release_frame, 35)
        self.assertEqual(phases.right_close_frame, 20)
        self.assertEqual(phases.right_release_frame, 60)
        self.assertEqual(phases.first_close_arm, "left")
        self.assertEqual(phases.first_release_arm, "left")

    def test_predicted_short_tail_has_one_frame_safety_margin(self) -> None:
        self.assertEqual(
            target_length_rejection(60, 30),
            ("target_too_short", 30),
        )
        self.assertEqual(
            target_length_rejection(61, 30),
            (None, 31),
        )


class HumanFeedbackPromptRegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.default_phases = ArmPhaseLandmarks(
            left_close_frame=10,
            left_release_frame=40,
            right_close_frame=20,
            right_release_frame=60,
            first_close_arm="left",
            first_release_arm="left",
        )

    def test_all_50_families_have_deterministic_policy(self) -> None:
        self.assertEqual(len(ROBOTWIN_TASKS), 50)
        self.assertEqual(len(HUMAN_REWRITE_FAMILIES), 9)
        observed_rewrites = set()
        for family in ROBOTWIN_TASKS:
            phases = self.default_phases
            if family == "place_bread_skillet":
                phases = ArmPhaseLandmarks(
                    left_close_frame=10,
                    left_release_frame=40,
                    right_close_frame=10,
                    right_release_frame=None,
                    first_close_arm="both",
                    first_release_arm="left",
                )
            result = build_prompt(
                "Use the visible object to complete the source task",
                family,
                phases,
            )
            if result.policy.startswith("human_rewrite/"):
                observed_rewrites.add(family)
            else:
                self.assertEqual(result.policy, "source_exact/normalized")
                self.assertIn(
                    "Use the visible object to complete the source task",
                    result.prompt,
                )
        self.assertEqual(observed_rewrites, set(HUMAN_REWRITE_FAMILIES))

    def test_approved_rewrite_texts(self) -> None:
        expected_fragments = {
            "click_bell": "Tap the top center",
            "handover_block": "hand it to the right arm",
            "hanging_mug": "repositioned mug",
            "place_cans_plasticbox": "then use the right arm",
            "place_container_plate": "bowl-shaped container",
            "place_dual_shoes": "toe pointing left",
            "stack_bowls_two": "two-bowl stack",
        }
        for family, fragment in expected_fragments.items():
            self.assertIn(
                fragment,
                build_prompt("source", family, self.default_phases).prompt,
            )

    def test_dynamic_arm_prompts_and_fail_closed(self) -> None:
        bread = ArmPhaseLandmarks(
            left_close_frame=10,
            left_release_frame=40,
            right_close_frame=10,
            right_release_frame=None,
            first_close_arm="both",
            first_release_arm="left",
        )
        self.assertIn(
            "right arm to hold the skillet",
            build_prompt("source", "place_bread_skillet", bread).prompt,
        )
        self.assertIn(
            "object-placement step with the left arm",
            build_prompt(
                "Put the toy car in the basket",
                "place_object_basket",
                self.default_phases,
            ).prompt,
        )
        unresolved = ArmPhaseLandmarks(
            left_close_frame=None,
            left_release_frame=None,
            right_close_frame=None,
            right_release_frame=None,
            first_close_arm=None,
            first_release_arm=None,
        )
        for family in ("place_bread_skillet", "place_object_basket"):
            with self.assertRaisesRegex(ValueError, "prompt_phase_unresolved"):
                build_prompt("source", family, unresolved)


class VisualAnalysisTest(unittest.TestCase):
    def test_first_sustained_side_motion(self) -> None:
        frames = np.full(
            (40, ANALYSIS_HEIGHT, ANALYSIS_WIDTH),
            128,
            dtype=np.uint8,
        )
        for index in range(10, len(frames)):
            x = min(25, index - 10)
            frames[index, 40:70, x : x + 18] = 15
        audit = analyze_frames(frames)
        self.assertGreaterEqual(audit.first_sustained_side_motion_frame, 10)
        self.assertLessEqual(audit.first_sustained_side_motion_frame, 12)
        self.assertGreater(audit.peak_side_motion_ratio, 0.003)


class ReviewHtmlTest(unittest.TestCase):
    def test_two_per_family_review_contract(self) -> None:
        records = []
        for family_index, family in enumerate(ROBOTWIN_TASKS):
            for offset in (275, 412):
                episode = family_index * 550 + offset
                records.append(
                    {
                        "sample_id": f"Task_131_sample_{episode:09d}",
                        "episode_index": episode,
                        "family": family,
                        "source_instruction": "source",
                        "prompt": "prompt",
                        "prompt_policy": (
                            "human_rewrite/test"
                            if family in HUMAN_REWRITE_FAMILIES
                            else "source_exact/normalized"
                        ),
                        "split": 30,
                        "target_frames": 100,
                        "fingerprint": f"{episode:064x}",
                    }
                )
        page = build_page(
            records,
            media_url_prefix="https://example.test/media",
            expected_head_sha="a" * 40,
            pr_number=204,
        )
        self.assertEqual(page.count('class="sample '), 100)
        self.assertEqual(page.count("<video "), 200)
        self.assertEqual(page.count(" data-src="), 200)
        self.assertNotIn("<video controls playsinline preload=\"metadata\" src=", page)
        self.assertIn("41 families use normalized source instructions", page)
        self.assertIn("task131-v04-gate-a-decisions/1", page)


class ProvisionalSafetyTest(unittest.TestCase):
    def test_full_generation_requires_explicit_post_gate_b_unlock(self) -> None:
        self.assertIsNotNone(
            validate_provisional_scope(
                episode_indices=None,
                num_samples=None,
                source_alignment_audit=False,
                publish_uri=None,
                full_generation_approved=False,
            )
        )
        self.assertIsNone(
            validate_provisional_scope(
                episode_indices={1, 2},
                num_samples=None,
                source_alignment_audit=False,
                publish_uri=(
                    "s3://__OMNI_TV2V_BUCKET__/validation/"
                    "Task_131_robot_table_manipulation_prediction/"
                ),
                full_generation_approved=False,
            )
        )
        self.assertIsNone(
            validate_provisional_scope(
                episode_indices={1, 2},
                num_samples=None,
                source_alignment_audit=False,
                publish_uri=None,
                full_generation_approved=False,
            )
        )
        self.assertIsNone(
            validate_provisional_scope(
                episode_indices=None,
                num_samples=None,
                source_alignment_audit=True,
                publish_uri=None,
                full_generation_approved=False,
            )
        )
        self.assertIsNone(
            validate_provisional_scope(
                episode_indices=None,
                num_samples=None,
                source_alignment_audit=False,
                publish_uri=None,
                full_generation_approved=True,
            )
        )

    def test_approved_full_generation_is_complete_and_local_only(self) -> None:
        self.assertIsNotNone(
            validate_provisional_scope(
                episode_indices={1},
                num_samples=None,
                source_alignment_audit=False,
                publish_uri=None,
                full_generation_approved=True,
            )
        )
        self.assertIsNotNone(
            validate_provisional_scope(
                episode_indices=None,
                num_samples=10,
                source_alignment_audit=False,
                publish_uri=None,
                full_generation_approved=True,
            )
        )
        self.assertIsNotNone(
            validate_provisional_scope(
                episode_indices=None,
                num_samples=None,
                source_alignment_audit=False,
                publish_uri="s3://__OMNI_TV2V_BUCKET__/final/taxonomy/example/",
                full_generation_approved=True,
            )
        )


class MetadataTest(unittest.TestCase):
    def test_v1_1_order_and_fingerprint(self) -> None:
        sample_id = "Task_131_robot_table_manipulation_prediction_000000000"
        metadata = {
            "schema_version": "1.1",
            "sample_id": sample_id,
            "task": {
                "id": "Task_131",
                "name": "robot_table_manipulation_prediction",
                "modality": "v2v",
            },
            "source": {
                "dataset": "lerobot/robotwin_unified",
                "split": "train",
                "sample_id": "episode_000000",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/example#episode_index=0",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": 640,
                    "height": 480,
                    "fps": 30.0,
                    "num_frames": 30,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": 640,
                    "height": 480,
                    "fps": 30.0,
                    "num_frames": 86,
                },
            },
            "pipeline": {
                "name": "robot_table_manipulation_prediction",
                "version": "0.4.0",
            },
            "optional": {"source_episode": {"episode_index": 0}},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(metadata, sample_id)
        serialized = json.loads(json.dumps(metadata))
        self.assertEqual(
            list(serialized),
            [
                "schema_version",
                "sample_id",
                "task",
                "source",
                "media",
                "pipeline",
                "optional",
                "identity",
            ],
        )
        baseline = metadata["identity"]["sample_fingerprint"]
        changed_nonidentity = copy.deepcopy(metadata)
        changed_nonidentity["sample_id"] = (
            "Task_131_robot_table_manipulation_prediction_000000001"
        )
        changed_nonidentity["pipeline"]["version"] = "9.9.9"
        changed_nonidentity["media"]["target"]["num_frames"] = 100
        self.assertEqual(
            compute_sample_fingerprint(changed_nonidentity),
            baseline,
        )
        changed_identity = copy.deepcopy(metadata)
        changed_identity["optional"]["source_episode"]["episode_index"] = 1
        self.assertNotEqual(
            compute_sample_fingerprint(changed_identity),
            baseline,
        )

    def test_validation_prefix_binding(self) -> None:
        sha = "a" * 40
        with self.assertRaises(ValueError):
            ValidationStore(
                "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_131/",
                expected_head_sha=sha,
                region="us-east-2",
            )
        with self.assertRaises(ValueError):
            ValidationStore(
                "s3://__OMNI_TV2V_BUCKET__/validation/"
                "Task_131_robot_table_manipulation_prediction/pr-204/"
                f"{'b' * 40}/gate-b/",
                expected_head_sha=sha,
                region="us-east-2",
            )


if __name__ == "__main__":
    unittest.main()
