from __future__ import annotations

import importlib.util
import itertools
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src import config
from src.contracts import build_sample
from src.overlay import render_overlay
from src.source import (
    Window,
    discover_transition_windows,
    interleave_full_candidates,
    minimum_repeat_frame_mapping,
    select_formal_validation,
    select_full_window,
    topology_coverage_score,
    transition_labels_for_span,
)
from src.topology import (
    assert_three_repeat_determinism,
    contact_active,
    engagement_from_object_contact,
    measure_replay_state_difference,
    normalize_contacts,
)


class SourceTests(unittest.TestCase):
    def test_transition_windows_cover_every_start_and_remain_transition_only(self):
        states = [{"contact": False, "grasped": False} for _ in range(130)]
        for index in range(20, 130):
            states[index] = {"contact": True, "grasped": index >= 100}
        windows = discover_transition_windows("pull_cube_tool", 7, states)
        self.assertEqual(len(windows), 50)
        self.assertEqual(
            [(item.start_step, item.stop_step) for item in windows],
            [(start, start + 81) for start in range(50)],
        )
        self.assertEqual(
            windows[0].source_window_id,
            "Task_313_pull_cube_tool_episode-000007_steps-000000-000080",
        )

    def test_success_alone_is_not_a_topology_transition(self):
        states = [{"contact": False, "success": index >= 20} for index in range(40)]
        self.assertEqual(discover_transition_windows("pull_cube_tool", 9, states), ())

    def test_exact_selected_span_allows_empty_formal_transition_labels(self):
        states = [
            {"contact/gripper-charger": False, "grasped": False}
            for _ in range(100)
        ]
        self.assertEqual(
            transition_labels_for_span(states, start_step=10, stop_step=91),
            (),
        )
        worker = (PIPELINE_ROOT / "scripts" / "replay_worker.py").read_text()
        self.assertNotIn(
            "requested window is not a unique qualifying candidate", worker
        )

    def test_short_episode_uses_every_frame_with_theoretical_minimum_repeats(self):
        states = [{"contact": index >= 7, "grasped": index >= 7} for index in range(40)]
        windows = discover_transition_windows("poke_cube", 3, states)
        self.assertEqual(
            [(item.start_step, item.stop_step) for item in windows], [(0, 40)]
        )
        mapping = minimum_repeat_frame_mapping(40)
        self.assertEqual(len(mapping), 81)
        self.assertEqual(sorted(set(mapping)), list(range(40)))
        self.assertEqual(len(mapping) - len(set(mapping)), 41)
        self.assertTrue(
            all(left <= right for left, right in itertools.pairwise(mapping))
        )
        self.assertEqual(minimum_repeat_frame_mapping(81), tuple(range(81)))

    def test_topology_coverage_prefers_visible_engagement_over_earlier_grasp(self):
        states = [
            {
                "contact/gripper-tool": index >= 8,
                "contact/tool-cube": index >= 44,
                "grasped": index >= 8,
                "engaged": index >= 44,
            }
            for index in range(160)
        ]
        for index in range(100, 160):
            states[index]["contact/tool-cube"] = True
            states[index]["engaged"] = True
        early = Window("pull_cube_tool", 1, 0, 81, ("step-000008/grasped:on",))
        engaged = Window("pull_cube_tool", 1, 64, 145, ("step-000100/engaged:on",))
        self.assertGreater(
            topology_coverage_score(engaged, states),
            topology_coverage_score(early, states),
        )

    def test_prompt_describes_video_only_conditional_state_cues(self):
        self.assertEqual(
            set(config.PROMPTS_BY_SLUG), {spec.slug for spec in config.ENVIRONMENTS}
        )
        self.assertEqual(
            len(set(config.PROMPTS_BY_SLUG.values())), len(config.ENVIRONMENTS)
        )
        for spec in config.ENVIRONMENTS:
            prompt = config.prompt_for_environment(spec)
            self.assertNotIn("Reference", prompt)
            self.assertIn("robot-manipulation Input", prompt)
            self.assertIn("preserve all 81 frames", prompt)
            self.assertIn("only around", prompt)
            self.assertIn("interaction is inactive", prompt)
            self.assertIn("bottom state bar", prompt)
            self.assertIn("extend the Target canvas only downward", prompt)
            self.assertIn("native size", prompt)
            self.assertIn("monotonic task-stage", prompt)
            self.assertIn("Never regress", prompt)
            self.assertIn("instantaneous", prompt)
            self.assertIn(
                "Do not infer completion merely from tool-object contact", prompt
            )
            self.assertIn("TASK COMPLETE remains active through the end", prompt)
        self.assertIn(
            "strictly less than 0.6 m", config.PROMPTS_BY_SLUG["pull_cube_tool"]
        )
        self.assertIn("strictly less than 0.05 m", config.PROMPTS_BY_SLUG["poke_cube"])
        self.assertIn(
            "maximum absolute non-gripper joint velocity is at most 0.2",
            config.PROMPTS_BY_SLUG["poke_cube"],
        )
        self.assertIn(
            "x greater than or equal to -0.015 m",
            config.PROMPTS_BY_SLUG["peg_insertion_side"],
        )
        self.assertIn(
            "peg radius plus 0.003 m clearance",
            config.PROMPTS_BY_SLUG["peg_insertion_side"],
        )
        self.assertIn(
            "position error from the receptacle goal pose is at most 0.005 m",
            config.PROMPTS_BY_SLUG["plug_charger"],
        )
        self.assertIn(
            "rotation error from that goal pose is at most 0.2 rad",
            config.PROMPTS_BY_SLUG["plug_charger"],
        )
        with self.assertRaisesRegex(ValueError, "unknown Prompt environment slug"):
            config.prompt_for_environment("unknown")

    def test_state_phase_labels_follow_replay_predicates(self):
        self.assertEqual(
            config.state_phase_index(grasped=False, engaged=False, success=False), 0
        )
        self.assertEqual(
            config.state_phase_index(grasped=True, engaged=False, success=False), 1
        )
        self.assertEqual(
            config.state_phase_index(grasped=True, engaged=True, success=False), 2
        )
        self.assertEqual(
            config.state_phase_index(grasped=False, engaged=False, success=True), 3
        )

    def test_state_phase_progression_is_monotonic_and_latched(self):
        phases = config.monotonic_state_phase_indices(
            grasped=[False, True, False, True, True, False, False],
            engaged=[False, False, False, True, False, False, False],
            success=[False, False, False, False, False, True, False],
        )
        self.assertEqual(phases, (0, 1, 1, 2, 2, 3, 3))
        self.assertTrue(
            all(left <= right for left, right in itertools.pairwise(phases))
        )

    def test_state_phase_progression_rejects_mismatched_sequences(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            config.monotonic_state_phase_indices(
                grasped=[True], engaged=[], success=[False]
            )

    def test_frozen_gate_b_selection_has_exact_coverage(self):
        selection = json.loads((PIPELINE_ROOT / "gate_b_selection.json").read_text())
        self.assertEqual(
            selection["schema_version"], "tv2v-task313-gate-b-selection/3"
        )
        self.assertEqual(selection["formal_validation_sample_count"], 8)
        samples = selection["samples"]
        self.assertEqual(len(samples), 8)
        self.assertEqual(len({sample["sample_id"] for sample in samples}), 8)
        self.assertEqual(
            [sample["sample_id"] for sample in samples],
            [
                f"Task_313_tool_mediated_contact_topology_state_visualization_{index:09d}"
                for index in range(1, 9)
            ],
        )
        self.assertTrue(
            all(
                re.fullmatch(
                    r"Task_313_[a-z0-9_]+_episode-[0-9]{6}_steps-[0-9]{6}-[0-9]{6}",
                    sample["source_window_id"],
                )
                for sample in samples
            )
        )
        self.assertTrue(
            all(
                any("/engaged:on" in label for label in sample["transitions"])
                for sample in samples
            )
        )
        self.assertTrue(
            all(
                left["env_slug"] != right["env_slug"]
                for left, right in itertools.pairwise(samples)
            )
        )
        for spec in config.ENVIRONMENTS:
            rows = [sample for sample in samples if sample["env_slug"] == spec.slug]
            self.assertEqual(len(rows), 2)
            self.assertEqual(len({sample["episode_id"] for sample in rows}), 2)
            self.assertTrue(
                all(0 < sample["source_frame_count"] <= 81 for sample in rows)
            )
            self.assertTrue(all(sample["output_frame_count"] == 81 for sample in rows))
            self.assertTrue(
                all(
                    sample["repeated_frame_count"] == 81 - sample["source_frame_count"]
                    for sample in rows
                )
            )
            self.assertTrue(all(sample["transitions"] for sample in rows))
            self.assertTrue(
                all(
                    sample["replay_state_difference_policy"]
                    == "diagnostic-only-no-numeric-rejection"
                    for sample in rows
                )
            )
            self.assertTrue(
                all(
                    sample["render_visibility_policy"]
                    == "all-three-role-masks-nonempty-every-source-frame"
                    for sample in rows
                )
            )

    def test_formal_selection_is_two_distinct_episodes_per_environment(self):
        windows = []
        for spec in config.ENVIRONMENTS:
            windows.extend(
                [
                    Window(spec.slug, 1, 16, 97, ("x:on",)),
                    Window(spec.slug, 1, 0, 81, ("x:on",)),
                    Window(spec.slug, 2, 32, 113, ("x:off",)),
                ]
            )
        selected = select_formal_validation(windows)
        self.assertEqual(len(selected), 8)
        for spec in config.ENVIRONMENTS:
            rows = [item for item in selected if item.env_slug == spec.slug]
            self.assertEqual({item.episode_id for item in rows}, {1, 2})
            self.assertEqual([item.start_step for item in rows], [0, 32])

    def test_full_selection_uses_one_best_window_per_episode(self):
        states = [
            {
                "contact/gripper-tool": index >= 8,
                "contact/tool-cube": index >= 100,
                "grasped": index >= 8,
                "engaged": index >= 100,
            }
            for index in range(160)
        ]
        selected = select_full_window("pull_cube_tool", 12, states)
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual((selected.start_step, selected.stop_step), (79, 160))

    def test_full_selection_falls_back_to_next_render_eligible_window(self):
        states = [
            {
                "contact/gripper-tool": index >= 8,
                "contact/tool-cube": index >= 100,
                "grasped": index >= 8,
                "engaged": index >= 100,
            }
            for index in range(160)
        ]
        checked = []

        def eligible(window):
            checked.append(window.start_step)
            return window.start_step != 79

        selected = select_full_window(
            "pull_cube_tool", 12, states, eligible=eligible
        )
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual((selected.start_step, selected.stop_step), (78, 159))
        self.assertEqual(checked, [79, 78])

    def test_full_candidates_are_round_robin_and_continuously_numbered(self):
        candidates = {
            spec.slug: [
                {
                    "env_slug": spec.slug,
                    "episode_id": episode_id,
                    "start_step": 0,
                    "stop_step_exclusive": 81,
                    "source_window_id": (
                        f"Task_313_{spec.slug}_episode-{episode_id:06d}_steps-000000-000080"
                    ),
                }
                for episode_id in range(2 if spec.slug != "poke_cube" else 1)
            ]
            for spec in config.ENVIRONMENTS
        }
        selected = interleave_full_candidates(candidates)
        self.assertEqual(len(selected), 7)
        self.assertEqual(
            [item["env_slug"] for item in selected[:4]],
            [spec.slug for spec in config.ENVIRONMENTS],
        )
        self.assertEqual(
            [item["sample_id"] for item in selected],
            [
                f"Task_313_tool_mediated_contact_topology_state_visualization_{index:09d}"
                for index in range(1, 8)
            ],
        )


class TopologyTests(unittest.TestCase):
    def test_contact_whitelist_uses_simulator_nonzero_contact(self):
        spec = config.ENV_BY_SLUG["poke_cube"]
        contacts = normalize_contacts(
            spec,
            {
                ("gripper", "peg"): 0.0,
                ("peg", "cube"): np.nextafter(0.0, 1.0),
            },
        )
        self.assertEqual(contacts, (("peg", "cube"),))
        with self.assertRaisesRegex(ValueError, "non-whitelisted"):
            normalize_contacts(spec, {("gripper", "cube"): 1.0})
        self.assertFalse(contact_active(0.0))
        self.assertTrue(contact_active(np.nextafter(0.0, 1.0)))
        self.assertFalse(engagement_from_object_contact(False))
        self.assertTrue(engagement_from_object_contact(True))

    def test_replay_state_difference_is_diagnostic_only(self):
        stored = {"actor/angular_velocity": np.array([1.0, 2.0])}
        observed = {"actor/angular_velocity": np.array([101.0, -50.0])}
        self.assertEqual(
            measure_replay_state_difference(observed, stored),
            {"actor/angular_velocity": 100.0},
        )
        with self.assertRaisesRegex(ValueError, "shape differs"):
            measure_replay_state_difference(
                {"actor/angular_velocity": np.array([1.0])}, stored
            )

    def test_hidden_numeric_rejection_constants_are_absent(self):
        for name in (
            "CONTACT_FORCE_THRESHOLD_N",
            "STATE_ABS_TOLERANCE",
            "STATE_REL_TOLERANCE",
            "REPLAY_COMPONENT_ABS_TOLERANCES",
            "WINDOW_STRIDE",
            "STATE_RICH_SCAN_EPISODE_LIMIT",
        ):
            self.assertFalse(hasattr(config, name), name)
        worker = (PIPELINE_ROOT / "scripts" / "replay_worker.py").read_text()
        self.assertNotIn("max_angle=", worker)
        self.assertNotIn("maximum_replay_error_ratio", worker)

    def test_exactly_three_identical_repeats(self):
        record = {"rgb_sha256": "a", "contact": [True, False], "success": [False, True]}
        self.assertEqual(
            len(assert_three_repeat_determinism([record, record, record])), 64
        )
        with self.assertRaisesRegex(ValueError, "determinism failed"):
            assert_three_repeat_determinism(
                [record, record, {**record, "rgb_sha256": "b"}]
            )


class OverlayTests(unittest.TestCase):
    def test_modal_masks_markers_and_pair_outlines(self):
        rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        masks = {
            "gripper": np.pad(np.ones((16, 16), bool), ((200, 296), (40, 456))),
            "peg": np.pad(np.ones((16, 16), bool), ((200, 296), (240, 256))),
            "cube": np.pad(np.ones((16, 16), bool), ((200, 296), (440, 56))),
        }
        frame = render_overlay(
            rgb,
            masks,
            roles=("gripper", "peg", "cube"),
            contact_points_xy=((248.0, 208.0),),
            state_phase_index=2,
            frame_index=7,
            frame_count=config.WINDOW_STEPS,
            grasped_roles=("gripper", "peg"),
            engaged_roles=("peg", "cube"),
        )
        self.assertEqual(frame.shape, (512 + config.STATE_BAR_HEIGHT_PX, 512, 3))
        self.assertTrue(np.array_equal(frame[208, 248], config.CONTACT_RGB))
        self.assertTrue(np.any(np.all(frame == config.GRASP_RGB, axis=2)))
        self.assertTrue(np.any(np.all(frame == config.ENGAGED_RGB, axis=2)))
        self.assertFalse(np.array_equal(frame[208, 48], rgb[208, 48]))
        self.assertTrue(
            np.any(frame[512:] != np.asarray(config.STATE_BAR_BACKGROUND_RGB))
        )


class CanonicalSampleTests(unittest.TestCase):
    def test_build_and_resume_canonical_sample(self):
        spec = config.ENV_BY_SLUG["pull_cube_tool"]
        frames = np.zeros((config.WINDOW_STEPS, 32, 32, 3), dtype=np.uint8)
        target = np.zeros(
            (
                config.WINDOW_STEPS,
                32 + config.STATE_BAR_HEIGHT_PX,
                32,
                3,
            ),
            dtype=np.uint8,
        )
        target[:, :32] = frames
        target[:, 8:24, 8:24, 1] = 255
        manifest = {
            "repeat_records": [{"same": True}] * 3,
            "frame_mapping_source_steps": list(range(config.WINDOW_STEPS)),
            "all_source_frames_used": True,
            "repeated_frame_count": 0,
            "minimum_repeated_frame_count": 0,
        }
        sample_id = (
            "Task_313_tool_mediated_contact_topology_state_visualization_000000001"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = build_sample(
                output_root=root,
                sample_id=sample_id,
                source_episode_id=1,
                source_start_step=0,
                source_stop_step=81,
                spec=spec,
                input_frames=frames,
                target_frames=target,
                transitions=("step-000010/grasped:on",),
                replay_manifest=manifest,
                pipeline_commit="a" * 40,
            )
            self.assertFalse(first["resumed"])
            second = build_sample(
                output_root=root,
                sample_id=sample_id,
                source_episode_id=1,
                source_start_step=0,
                source_stop_step=81,
                spec=spec,
                input_frames=frames,
                target_frames=target,
                transitions=("step-000010/grasped:on",),
                replay_manifest=manifest,
                pipeline_commit="a" * 40,
            )
            self.assertTrue(second["resumed"])
            metadata = json.loads((root / sample_id / "metadata.json").read_text())
            self.assertEqual(metadata["schema_version"], "1.2")
            self.assertEqual(metadata["task"]["modality"], "v2v")
            self.assertNotIn("reference", metadata)
            self.assertEqual(
                metadata["optional"]["evaluation"]["target_video_scored_frame_start"], 0
            )
            self.assertEqual(metadata["media"]["input"]["width"], 32)
            self.assertEqual(metadata["media"]["target"]["width"], 32)
            self.assertEqual(
                metadata["media"]["target"]["height"],
                32 + config.STATE_BAR_HEIGHT_PX,
            )
            self.assertEqual(
                {path.name for path in (root / sample_id).iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )


class PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = PIPELINE_ROOT / "scripts" / "publish_validation.py"
        module_spec = importlib.util.spec_from_file_location(
            "task313_publish_validation", path
        )
        cls.publisher = importlib.util.module_from_spec(module_spec)
        assert module_spec.loader is not None
        module_spec.loader.exec_module(cls.publisher)
        final_path = PIPELINE_ROOT / "scripts" / "publish_final.py"
        final_spec = importlib.util.spec_from_file_location(
            "task313_publish_final", final_path
        )
        cls.final_publisher = importlib.util.module_from_spec(final_spec)
        assert final_spec.loader is not None
        final_spec.loader.exec_module(cls.final_publisher)

    def test_prefix_is_exact_and_content_addressed(self):
        run_id = "a" * 64
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/validation/"
            "Task_313_tool_mediated_contact_topology_state_visualization/"
            f"runs/{run_id}/gate-b/"
        )
        self.assertEqual(self.publisher.parse_prefix(expected, run_id)[0], "__OMNI_TV2V_BUCKET__")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.publisher.parse_prefix(expected.replace("gate-b", "gate-c"), run_id)
        with self.assertRaisesRegex(ValueError, "lowercase"):
            self.publisher.parse_prefix(expected, "not-a-digest")

    def test_final_prefix_is_exact_and_unversioned(self):
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
            "Task_313_tool_mediated_contact_topology_state_visualization/"
        )
        self.assertEqual(
            self.final_publisher.parse_final_prefix(expected)[0], "__OMNI_TV2V_BUCKET__"
        )
        with self.assertRaisesRegex(ValueError, "exact canonical"):
            self.final_publisher.parse_final_prefix(expected + "runs/abc/")


if __name__ == "__main__":
    unittest.main()
