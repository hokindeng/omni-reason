"""Tiny text/number fixtures only: these tests never render or download media."""
from dataclasses import replace
import hashlib
import unittest

from gate_b_readiness import (
    CandidateReadiness, FrameWitness, MediaReadback, check_review_scope,
    check_split_groups, watch_for,
)
from scene_prompt_contract import BackgroundDescription, SceneLayer, Replacement, ScenePlan


def h(label):
    return hashlib.sha256(str(label).encode()).hexdigest()


def fixture(start=0, design="snow", source="synthetic-unit-test-trajectory"):
    plan = ScenePlan(
        trajectory_id=source,
        window_start_frame=start,
        source_frame_ids=tuple(range(start, start + 81)),
        target_frame_ids=tuple(range(start, start + 81)),
        target_scene="a snowy mountain valley",
        replacements=(
            Replacement("ridge", "background", "grassy hills", "in the distance",
                        "snow-covered mountains", "jagged peaks", "snow and exposed stone",
                        "white and slate gray", h("ridge-asset"), (0, 40, 80), (0, 40, 80)),
            Replacement("bush", "static_scenery", "leafy bushes", "near the lower left edge",
                        "bare shrubs", "thin branching stems", "dry wood with snow caps",
                        "brown and white", h("bush-asset"), (0, 40, 80), (0, 40, 80)),
        ),
        renderer_design_sha256=h(design),
        background=BackgroundDescription("the grassy landscape", (
            SceneLayer("distance", "Use jagged white and slate-gray snow-covered mountains in the distance", ("ridge",)),
            SceneLayer("foreground", "Add bare brown shrubs with thin branches and white snow caps near the lower left edge", ("bush",)),
        ), "Remove the original grassy hills and leafy bushes"),
    )
    media = MediaReadback(512, 512, 81, 15, 1, 5.4, tuple(h((source, start, i)) for i in range(81)),
                          512, 512, False)
    frames = tuple(
        FrameWitness(i, i, h((i, "state")), h((i, "state")), h((i, "camera")),
                     h((i, "camera")), h((i, "entity")), h((i, "entity")),
                     0.0, 0.0, False, False, False, 100)
        for i in range(start, start + 81)
    )
    return CandidateReadiness(plan, media, media, frames, plan.prompt(),
                              h("source-inventory"), h("scene-annotation"), source, h((source, "scene-evidence")))


class ReadinessTests(unittest.TestCase):
    def test_complete_same_window(self):
        fixture().validate()
        fixture(81).validate()

    def test_no_upscale_even_if_encoded_size_matches(self):
        base = fixture()
        with self.assertRaises(ValueError):
            replace(base, input_media=replace(base.input_media, renderer_width=64)).validate()

    def test_resampling_rejected(self):
        base = fixture()
        with self.assertRaises(ValueError):
            replace(base, target_media=replace(base.target_media, resampled=True)).validate()

    def test_short_clip_rejected(self):
        base = fixture()
        with self.assertRaises(ValueError):
            replace(base, input_media=replace(base.input_media, num_frames=24)).validate()

    def test_slowed_clip_rejected(self):
        base = fixture()
        with self.assertRaises(ValueError):
            replace(base, target_media=replace(base.target_media, fps_numerator=5)).validate()

    def test_wrong_duration_rejected(self):
        base = fixture()
        with self.assertRaises(ValueError):
            replace(base, target_media=replace(base.target_media, duration_seconds=1.6)).validate()

    def test_sparse_audit_rejected(self):
        base = fixture()
        with self.assertRaises(ValueError):
            replace(base, frames=base.frames[::10]).validate()

    def test_wrong_future_frame_rejected(self):
        base = fixture()
        frames = (replace(base.frames[0], target_frame_id=24),) + base.frames[1:]
        with self.assertRaises(ValueError):
            replace(base, frames=frames).validate()

    def test_foreground_restyle_rejected(self):
        base = fixture()
        frames = base.frames[:-1] + (replace(base.frames[-1], target_entity_rgba_sha256=h("changed")),)
        with self.assertRaises(ValueError):
            replace(base, frames=frames).validate()

    def test_state_camera_reward_or_done_drift_rejected(self):
        base = fixture()
        changes = ({"target_state_sha256": h("changed")}, {"target_camera_sha256": h("changed")},
                   {"target_reward": 1.0}, {"target_done": True}, {"unexpected_reset": True},
                   {"visible_entity_pixels": 0})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                frames = (replace(base.frames[0], **change),) + base.frames[1:]
                replace(base, frames=frames).validate()

    def test_generic_prompt_rejected(self):
        with self.assertRaises(ValueError):
            replace(fixture(), original_prompt="Make it snowy.").validate()

    def test_watch_for_uses_sample_objects(self):
        checks = watch_for(fixture().plan)
        self.assertEqual(len(checks), 3)
        self.assertIn("snow-covered mountains in place of grassy hills in the distance", checks[1])
        self.assertNotIn("RLE", " ".join(checks))
        self.assertNotIn("Procgen", " ".join(checks))

    def test_eight_independent_inputs_and_scenes(self):
        check_review_scope(tuple(fixture(source=str(i)) for i in range(8)))

    def test_target_variants_of_same_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate Input"):
            check_review_scope(tuple(fixture(design=str(i)) for i in range(8)))

    def test_same_trajectory_later_windows_rejected(self):
        with self.assertRaisesRegex(ValueError, "independent source trajectories"):
            check_review_scope(tuple(fixture(start=i*81) for i in range(8)))

    def test_source_scene_repeated_with_new_seeds_rejected(self):
        with self.assertRaisesRegex(ValueError, "same source scenery"):
            check_review_scope(tuple(replace(fixture(source=str(i)), source_scene_group="same-background") for i in range(8)))

    def test_input_relabelled_under_new_source_id_rejected(self):
        first = fixture()
        candidates = tuple(fixture(source=str(i)) for i in range(8))
        with self.assertRaisesRegex(ValueError, "Duplicate Input"):
            check_review_scope(tuple(replace(c, input_media=first.input_media) for c in candidates))

    def test_missing_scene_group_evidence_rejected(self):
        candidates = tuple(fixture(source=str(i)) for i in range(8))
        with self.assertRaisesRegex(ValueError, "source-only grouping audit"):
            check_review_scope((replace(candidates[0], source_scene_evidence_sha256=""),) + candidates[1:])

    def test_identical_candidate_rejected(self):
        with self.assertRaises(ValueError):
            check_review_scope(tuple(fixture() for _ in range(8)))

    def test_all_windows_and_variants_share_split(self):
        first, second = fixture().plan, fixture(81, "desert").plan
        check_split_groups(((first, "train"), (second, "train")))
        with self.assertRaises(ValueError):
            check_split_groups(((first, "train"), (second, "test")))


if __name__ == "__main__":
    unittest.main()
