"""Focused checks for the Task_60 semantic-prompt contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.semantics import (  # noqa: E402
    SemanticManifestError,
    SemanticPrompt,
    load_semantic_manifest,
    metadata_semantics,
    render_prompt,
    semantic_from_metadata,
    validate_manifest_coverage,
)


class SemanticPromptTests(unittest.TestCase):
    def test_committed_manifest_is_full_and_prompts_are_action_specific_without_outcome_leakage(self) -> None:
        semantics = load_semantic_manifest()
        self.assertEqual(len(semantics), 31)
        validate_manifest_coverage(semantics, semantics)
        for semantic in semantics.values():
            prompt = render_prompt(semantic)
            self.assertEqual(prompt, f"Continue the video: {', then '.join(semantic.target_actions)}.")
            for action in semantic.target_actions:
                self.assertIn(action, prompt)
            self.assertNotIn(semantic.tracked_object.casefold(), prompt.casefold())
            for forbidden in ("hidden", "reveal", "reappear", "becomes visible", "snitch", "keyframe"):
                self.assertNotIn(forbidden, prompt.casefold())

    def test_metadata_round_trip_preserves_the_exact_prompt(self) -> None:
        semantic = SemanticPrompt(
            source_relative_path="tcow_rubric_cup_games/10_confuse/confuse1.mp4",
            tracked_object="yellow rubber duck",
            occluder="black mug",
            target_actions=("move the black mug aside",),
        )
        self.assertEqual(semantic_from_metadata(metadata_semantics(semantic)), semantic)
        self.assertEqual(
            render_prompt(semantic),
            "Continue the video: move the black mug aside.",
        )

    def test_cgt_frames_0002_and_0011_require_the_complete_ordered_two_cup_action_sequence(self) -> None:
        semantics = load_semantic_manifest()
        expected = ("lift the white teacup", "lift the blue plastic cup")
        for source in ("cgt_frames_0002.mp4", "cgt_frames_0011.mp4"):
            semantic = semantics[f"tcow_rubric_davis_ytb/dmpt_cgt/{source}"]
            self.assertEqual(semantic.target_actions, expected)
            self.assertEqual(
                render_prompt(semantic),
                "Continue the video: lift the white teacup, then lift the blue plastic cup.",
            )

    def test_multi_action_records_preserve_all_reviewed_visible_actions(self) -> None:
        semantics = load_semantic_manifest()
        self.assertEqual(
            semantics["tcow_rubric_davis_ytb/dmpt_cgt/cgt_frames_0092.mp4"].target_actions,
            ("shuffle the white plastic cups", "lift the white plastic cups"),
        )
        self.assertEqual(
            semantics["tcow_rubric_davis_ytb/dmpt_cgt/cgt_frames_0172.mp4"].target_actions,
            ("lift the two tan cups",),
        )
        self.assertEqual(
            semantics["tcow_rubric_office/2_teaduck/teaduck3_reveal.mp4"].target_actions,
            ("lift the tea box", "move the tea box aside"),
        )
        self.assertEqual(
            semantics["tcow_rubric_office/8_plantcupball/plantcupball2.mp4"].target_actions,
            ("move the plant pot", "pick up the item from the iridescent cup"),
        )

    def test_handball1_wave_places_the_held_item_on_the_table(self) -> None:
        semantics = load_semantic_manifest()
        semantic = semantics[
            "tcow_rubric_office/6_handball/handball1_wave.mp4"
        ]
        self.assertEqual(
            semantic.target_actions,
            ("place the held item on the table",),
        )
        prompt = render_prompt(semantic)
        self.assertEqual(
            prompt,
            "Continue the video: place the held item on the table.",
        )
        self.assertNotIn("shift the blue snack box", prompt.casefold())

    def test_coverage_is_fail_closed(self) -> None:
        semantic = SemanticPrompt("a.mp4", "object", "container", ("move the container",))
        with self.assertRaises(SemanticManifestError):
            validate_manifest_coverage({"a.mp4", "b.mp4"}, {"a.mp4": semantic})
        with self.assertRaises(SemanticManifestError):
            validate_manifest_coverage({"a.mp4"}, {"a.mp4": semantic, "b.mp4": semantic})


if __name__ == "__main__":
    unittest.main()
