from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata as validate_shared_metadata  # noqa: E402
from src.generator.contract import (  # noqa: E402
    PIPELINE_VERSION,
    RAW_VERSION_ID,
    action_order_signature,
    build_metadata,
    prompt_for_orders,
    prompt_for_tasks,
    validate_metadata,
    validate_metadata_set,
    validate_sample,
)
from scripts.generate import _formal_commit  # noqa: E402
from src.generator.dataset import (  # noqa: E402
    compose_initial_state,
    compose_scaled_initial_state,
    enumerate_candidates,
    enumerate_scaled_candidates,
    load_segments,
    write_manifest,
)
from src.generator.pipeline import (  # noqa: E402
    InsufficientCandidatesError,
    encode_video,
    generate_first_n,
    generate_scaled_first_n,
)
from src.generator.replay import (  # noqa: E402
    CALVIN_ENV_COMMIT,
    ReplayEngine,
    _assert_expected_light_delta,
    _assert_led_button_reset_consistency,
    validate_pair,
)
from src.generator.task_graph import (  # noqa: E402
    TASK_SPECS,
    classify_pair,
    classify_task_set,
    semantic_capacity,
)


COMMIT = "a" * 40
PROBE = {"width": 16, "height": 16, "fps": 30.0, "num_frames": 8}


class FakeRuntime:
    def __init__(self):
        self.completed: set[str] = set()
        self.step_index = 0
        self.robot_state = np.zeros(15, dtype=np.float64)
        self.robot_state[-1] = 1.0

    def _observation(self):
        value = self.step_index % 255
        return {"rgb_obs": {"rgb_static": np.full((16, 16, 3), value, dtype=np.uint8)}}

    def reset(self, robot_obs, scene_obs):
        del scene_obs
        self.completed = set()
        self.step_index = 0
        self.robot_state = np.asarray(robot_obs, dtype=np.float64).copy()
        return self._observation()

    def step(self, absolute_action):
        action = np.asarray(absolute_action)
        self.step_index += 1
        self.robot_state[:6] = action[:6]
        self.robot_state[-1] = action[6]
        if np.isclose(action[0], 10.0):
            self.completed.add("turn_on_lightbulb")
        if np.isclose(action[0], 20.0):
            self.completed.add("push_red_block_right")
        if np.isclose(action[0], 30.0):
            self.completed.add("open_drawer")
        if np.isclose(action[0], 40.0):
            self.completed.add("move_slider_left")
        return self._observation(), self.info()

    def state(self):
        return self.robot_state.copy()

    def info(self):
        return {
            "completed": set(self.completed),
            "scene_info": {
                "lights": {
                    "led": {"logical_state": 0},
                    "lightbulb": {
                        "logical_state": int("turn_on_lightbulb" in self.completed)
                    },
                },
                "buttons": {"base__button": {"logical_state": 0}},
            },
        }

    def achieved(self, start_info, end_info, tasks):
        return (set(end_info["completed"]) - set(start_info["completed"])) & tasks

    def close(self):
        return None


def _light_info(*, led: int, button: int, lightbulb: int = 0) -> dict:
    return {
        "scene_info": {
            "lights": {
                "led": {"logical_state": led},
                "lightbulb": {"logical_state": lightbulb},
            },
            "buttons": {"base__button": {"logical_state": button}},
        }
    }


def _actions(first_x: float, final_x: float) -> np.ndarray:
    first = np.array([first_x, 0, 0, 0, 0, 0, 1], dtype=np.float64)
    final = np.array([final_x, 0, 0, 0, 0, 0, 1], dtype=np.float64)
    return np.stack([first, final])


def _write_synthetic_dataset(root: Path, *, oracle_actions: bool = False) -> None:
    split = root / "training"
    annotations = split / "lang_annotations"
    annotations.mkdir(parents=True)
    hydra_config = split / ".hydra"
    hydra_config.mkdir()
    (hydra_config / "merged_config.yaml").write_text(
        "synthetic: true\n", encoding="utf-8"
    )
    np.save(
        annotations / "auto_lang_ann.npy",
        {
            "info": {"indx": np.array([[0, 1], [3, 4], [6, 7]])},
            "language": {
                "task": np.array(
                    ["turn_on_lightbulb", "push_red_block_right", "lift_blue_block_table"]
                ),
                "ann": np.array(["turn on light", "push red", "lift blue"]),
            },
        },
        allow_pickle=True,
    )
    np.save(split / "ep_start_end_ids.npy", np.array([[0, 7]]))
    oracle_x = {0: 1.0, 1: 10.0, 3: 2.0, 4: 20.0}
    for index in range(8):
        action_x = oracle_x.get(index, float(index)) if oracle_actions else float(index)
        np.savez(
            split / f"episode_{index:07d}.npz",
            actions=np.array([action_x, 0, 0, 0, 0, 0, 1], dtype=np.float64),
            robot_obs=np.r_[np.zeros(14), 1.0],
            scene_obs=np.full(24, index / 10.0),
        )


def _write_scaled_synthetic_dataset(root: Path, *, oracle_actions: bool = False) -> None:
    split = root / "training"
    annotations = split / "lang_annotations"
    annotations.mkdir(parents=True)
    hydra_config = split / ".hydra"
    hydra_config.mkdir()
    (hydra_config / "merged_config.yaml").write_text(
        "synthetic: true\n", encoding="utf-8"
    )
    ranges = np.array([[0, 1], [3, 4], [6, 7], [9, 10]])
    tasks = np.array(
        [
            "turn_on_lightbulb",
            "push_red_block_right",
            "open_drawer",
            "move_slider_left",
        ]
    )
    np.save(
        annotations / "auto_lang_ann.npy",
        {
            "info": {"indx": ranges},
            "language": {"task": tasks, "ann": tasks},
        },
        allow_pickle=True,
    )
    np.save(split / "ep_start_end_ids.npy", np.array([[0, 11]]))
    oracle_x = {
        0: 1.0,
        1: 10.0,
        3: 2.0,
        4: 20.0,
        6: 3.0,
        7: 30.0,
        9: 4.0,
        10: 40.0,
    }
    for index in range(12):
        action_x = oracle_x.get(index, float(index)) if oracle_actions else float(index)
        np.savez(
            split / f"episode_{index:07d}.npz",
            actions=np.array([action_x, 0, 0, 0, 0, 0, 1], dtype=np.float64),
            robot_obs=np.r_[np.full(14, index), 1.0],
            scene_obs=np.full(24, index / 10.0),
        )


class GeneratorTests(unittest.TestCase):
    def test_formal_commit_supports_sealed_export_and_rejects_false_head(self):
        with tempfile.TemporaryDirectory() as directory:
            sealed = Path(directory)
            with patch(
                "scripts.generate.resolve_clean_commit",
                side_effect=__import__("subprocess").CalledProcessError(128, ["git"]),
            ):
                self.assertEqual(_formal_commit(sealed, COMMIT), COMMIT)
                with self.assertRaisesRegex(ValueError, "requires --pipeline-commit"):
                    _formal_commit(sealed, None)
            with patch(
                "scripts.generate.resolve_clean_commit",
                return_value="b" * 40,
            ):
                with self.assertRaisesRegex(ValueError, "does not equal clean"):
                    _formal_commit(sealed, COMMIT)

    def test_runtime_pins_official_led_button_reset_fix(self):
        fixed_commit = "797142c588c21e76717268b7b430958dbd13bf48"
        self.assertEqual(CALVIN_ENV_COMMIT, fixed_commit)
        bootstrap = (TASK_ROOT / "scripts" / "bootstrap_runtime.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(f"calvin_env_commit={fixed_commit}", bootstrap)
        self.assertNotIn("1431a46bd36bde5903fb6345e68b5ccc30def666", bootstrap)

    def test_led_button_reset_and_direct_light_deltas_fail_closed(self):
        _assert_led_button_reset_consistency(_light_info(led=0, button=0))
        _assert_led_button_reset_consistency(_light_info(led=1, button=1))
        with self.assertRaisesRegex(ValueError, "LED/button reset mismatch"):
            _assert_led_button_reset_consistency(_light_info(led=1, button=0))

        _assert_expected_light_delta(
            "turn_on_led",
            _light_info(led=0, button=0),
            _light_info(led=1, button=1),
        )
        _assert_expected_light_delta(
            "turn_off_led",
            _light_info(led=1, button=1),
            _light_info(led=0, button=0),
        )
        with self.assertRaisesRegex(ValueError, "direct turn_off_led"):
            _assert_expected_light_delta(
                "turn_off_led",
                _light_info(led=1, button=1),
                _light_info(led=1, button=1),
            )

    def test_all_34_calvin_tasks_are_declared(self):
        self.assertEqual(len(TASK_SPECS), 34)

    def test_gripper_coupled_pair_is_not_reversible(self):
        result = classify_pair("lift_blue_block_table", "turn_on_lightbulb")
        self.assertFalse(result["reversible"])
        self.assertEqual(result["relationship"], "causal_or_gripper_coupled")

    def test_disjoint_empty_gripper_pair_is_reversible(self):
        result = classify_pair("turn_on_lightbulb", "push_red_block_right")
        self.assertTrue(result["reversible"])
        self.assertEqual(result["relationship"], "independent")

    def test_three_action_set_requires_pairwise_disjoint_resources(self):
        accepted = classify_task_set(
            ("turn_on_lightbulb", "push_red_block_right", "open_drawer")
        )
        self.assertTrue(accepted["reversible"])
        rejected = classify_task_set(
            ("push_red_block_left", "rotate_red_block_right", "open_drawer")
        )
        self.assertFalse(rejected["reversible"])
        self.assertEqual(rejected["relationship"], "shared_resource")
        maximum = classify_task_set(
            (
                "move_slider_left",
                "open_drawer",
                "turn_on_lightbulb",
                "turn_on_led",
                "push_red_block_right",
                "push_blue_block_right",
                "push_pink_block_right",
            )
        )
        self.assertTrue(maximum["reversible"])

    def test_supported_semantic_capacity_is_exact_for_two_through_four_actions(self):
        report = semantic_capacity()
        self.assertEqual(report["neutral_task_count"], 21)
        self.assertEqual(report["independent_scene_resource_count"], 7)
        observed = {
            row["actions_per_video"]: (
                row["compatible_action_sets"],
                row["input_target_order_pairs_per_set"],
                row["max_unique_semantic_signatures"],
            )
            for row in report["rows"]
        }
        self.assertEqual(
            observed,
            {
                2: (174, 2, 348),
                3: (780, 30, 23_400),
                4: (2_072, 552, 1_143_744),
            },
        )
        self.assertEqual(report["max_unique_semantic_signatures"], 1_167_492)

    def test_sparse_annotations_become_primitives_not_clip_continuity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_synthetic_dataset(root)
            segments = load_segments(root)
            self.assertEqual(len(segments), 3)
            candidates = list(enumerate_candidates(root, max_source_gap_frames=20))
            self.assertEqual(len(candidates), 1)
            candidate = candidates[0]
            self.assertEqual(candidate.segment_a.task, "turn_on_lightbulb")
            self.assertEqual(candidate.segment_b.task, "push_red_block_right")
            self.assertEqual(candidate.source_gap_frames, 1)
            robot_obs, scene_obs, audit = compose_initial_state(root, candidate)
            self.assertEqual(robot_obs.shape, (15,))
            np.testing.assert_allclose(scene_obs[:6], 0.0)
            np.testing.assert_allclose(scene_obs[6:12], 0.3)
            np.testing.assert_allclose(scene_obs[12:], 0.0)
            self.assertEqual(audit["copied_resources"], {"block_red": list(range(6, 12))})
            manifest = root / "evidence" / "candidate-manifest.json"
            self.assertEqual(write_manifest(iter(candidates), manifest), 1)
            expected_manifest = json.dumps(
                [candidate.to_dict() for candidate in candidates],
                ensure_ascii=False,
                indent=2,
            ) + "\n"
            self.assertEqual(
                manifest.read_text(encoding="utf-8"), expected_manifest
            )
            with self.assertRaises(FileExistsError):
                write_manifest(candidates, manifest)

    def test_candidates_never_cross_original_episode_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_synthetic_dataset(root)
            np.save(
                root / "training" / "ep_start_end_ids.npy",
                np.array([[0, 1], [2, 7]]),
            )
            candidates = list(enumerate_candidates(root, max_source_gap_frames=20))
            self.assertEqual(candidates, [])

    def test_scaled_manifest_expands_scene_and_order_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_scaled_synthetic_dataset(root)
            candidates = list(
                enumerate_scaled_candidates(
                    root,
                    actions_per_video=3,
                    scene_variants=2,
                    input_order_variants=2,
                    target_order_variants=3,
                    max_source_gap_frames=20,
                    max_source_span_frames=20,
                    max_candidates=12,
                )
            )
            self.assertEqual(len(candidates), 12)
            self.assertEqual({len(item.input_order) for item in candidates}, {3})
            self.assertTrue(all(set(item.input_order) == set(item.target_order) for item in candidates))
            self.assertTrue(all(item.input_order != item.target_order for item in candidates))
            self.assertEqual({item.scene_variant_index for item in candidates}, {0, 1})
            self.assertEqual(len({item.candidate_id for item in candidates}), 12)
            robot_zero, scene_zero, audit_zero = compose_scaled_initial_state(
                root, candidates[0]
            )
            scene_one_candidate = next(
                item for item in candidates if item.scene_variant_index == 1
            )
            robot_one, scene_one, audit_one = compose_scaled_initial_state(
                root, scene_one_candidate
            )
            self.assertFalse(np.array_equal(robot_zero, robot_one))
            self.assertFalse(np.array_equal(scene_zero, scene_one))
            self.assertNotEqual(audit_zero["robot_source"], audit_one["robot_source"])

            repeated = list(
                enumerate_scaled_candidates(
                    root,
                    actions_per_video=3,
                    scene_variants=2,
                    input_order_variants=2,
                    target_order_variants=3,
                    max_source_gap_frames=20,
                    max_source_span_frames=20,
                    max_candidates=12,
                )
            )
            self.assertEqual(
                [item.candidate_id for item in candidates],
                [item.candidate_id for item in repeated],
            )
            reseeded = list(
                enumerate_scaled_candidates(
                    root,
                    actions_per_video=3,
                    scene_variants=2,
                    input_order_variants=2,
                    target_order_variants=3,
                    order_seed=41,
                    scene_seed=73,
                    max_source_gap_frames=20,
                    max_source_span_frames=20,
                    max_candidates=12,
                )
            )
            self.assertNotEqual(
                [item.candidate_id for item in candidates],
                [item.candidate_id for item in reseeded],
            )

    def test_scaled_manifest_rejects_impossible_variant_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_scaled_synthetic_dataset(root)
            with self.assertRaisesRegex(ValueError, "input-order-variants"):
                list(
                    enumerate_scaled_candidates(
                        root,
                        actions_per_video=3,
                        input_order_variants=7,
                    )
                )
            with self.assertRaisesRegex(ValueError, "target-order-variants"):
                list(
                    enumerate_scaled_candidates(
                        root,
                        actions_per_video=3,
                        target_order_variants=6,
                    )
                )
            with self.assertRaisesRegex(ValueError, r"actions-per-video.*\[2, 4\]"):
                list(enumerate_scaled_candidates(root, actions_per_video=5))

    def test_action_counts_use_disjoint_canonical_sample_id_namespaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_scaled_synthetic_dataset(root)
            candidates_by_count = {
                action_count: next(
                    enumerate_scaled_candidates(
                        root,
                        actions_per_video=action_count,
                        max_source_gap_frames=20,
                        max_source_span_frames=20,
                    )
                )
                for action_count in (2, 3, 4)
            }
            self.assertEqual(
                candidates_by_count[2].sample_id,
                "S-269_temporal_rewrite_100000000",
            )
            self.assertEqual(
                candidates_by_count[3].sample_id,
                "S-269_temporal_rewrite_200000000",
            )
            self.assertEqual(
                candidates_by_count[4].sample_id,
                "S-269_temporal_rewrite_300000000",
            )
            self.assertEqual(
                len({item.sample_id for item in candidates_by_count.values()}), 3
            )
            with self.assertRaisesRegex(ValueError, "100M ID namespace"):
                replace(
                    candidates_by_count[4], index=100_000_000
                ).sample_id

    def test_replay_proves_both_orders_and_same_initial_frame(self):
        runtime = FakeRuntime()
        engine = ReplayEngine(runtime, transition_frames=2, settle_frames=1)
        robot_obs = np.r_[np.zeros(14), 1.0]
        scene_obs = np.zeros(24)
        actions = {
            "turn_on_lightbulb": _actions(1.0, 10.0),
            "push_red_block_right": _actions(2.0, 20.0),
        }
        input_result = engine.render_branch(
            robot_obs=robot_obs,
            scene_obs=scene_obs,
            order=("turn_on_lightbulb", "push_red_block_right"),
            actions_by_task=actions,
        )
        target_result = engine.render_branch(
            robot_obs=robot_obs,
            scene_obs=scene_obs,
            order=("push_red_block_right", "turn_on_lightbulb"),
            actions_by_task=actions,
        )
        audit = validate_pair(input_result, target_result)
        self.assertTrue(audit["valid"])
        self.assertEqual(input_result.first_frame_sha256, target_result.first_frame_sha256)
        self.assertEqual(input_result.phases[0].completion_action_frame, 1)
        self.assertEqual(target_result.phases[0].completion_action_frame, 1)

    def test_replay_proves_arbitrary_three_action_permutation(self):
        runtime = FakeRuntime()
        engine = ReplayEngine(runtime, transition_frames=2, settle_frames=1)
        actions = {
            "turn_on_lightbulb": _actions(1.0, 10.0),
            "push_red_block_right": _actions(2.0, 20.0),
            "open_drawer": _actions(3.0, 30.0),
        }
        source = ("turn_on_lightbulb", "push_red_block_right", "open_drawer")
        target = ("open_drawer", "turn_on_lightbulb", "push_red_block_right")
        input_result = engine.render_branch(
            robot_obs=np.r_[np.zeros(14), 1.0],
            scene_obs=np.zeros(24),
            order=source,
            actions_by_task=actions,
        )
        target_result = engine.render_branch(
            robot_obs=np.r_[np.zeros(14), 1.0],
            scene_obs=np.zeros(24),
            order=target,
            actions_by_task=actions,
        )
        audit = validate_pair(input_result, target_result)
        self.assertTrue(audit["valid"])
        self.assertEqual(len(input_result.phases), 3)
        self.assertEqual(prompt_for_orders(source, target).count(" → "), 2)

    def test_replay_proves_arbitrary_four_action_permutation(self):
        runtime = FakeRuntime()
        engine = ReplayEngine(runtime, transition_frames=2, settle_frames=1)
        actions = {
            "turn_on_lightbulb": _actions(1.0, 10.0),
            "push_red_block_right": _actions(2.0, 20.0),
            "open_drawer": _actions(3.0, 30.0),
            "move_slider_left": _actions(4.0, 40.0),
        }
        source = (
            "turn_on_lightbulb",
            "push_red_block_right",
            "open_drawer",
            "move_slider_left",
        )
        target = (
            "open_drawer",
            "turn_on_lightbulb",
            "move_slider_left",
            "push_red_block_right",
        )
        input_result = engine.render_branch(
            robot_obs=np.r_[np.zeros(14), 1.0],
            scene_obs=np.zeros(24),
            order=source,
            actions_by_task=actions,
        )
        target_result = engine.render_branch(
            robot_obs=np.r_[np.zeros(14), 1.0],
            scene_obs=np.zeros(24),
            order=target,
            actions_by_task=actions,
        )
        audit = validate_pair(input_result, target_result)
        self.assertTrue(audit["valid"])
        self.assertEqual(len(input_result.phases), 4)
        self.assertEqual(prompt_for_orders(source, target).count(" → "), 3)

    def test_transient_task_completion_is_rejected_at_phase_end(self):
        class TransientRuntime(FakeRuntime):
            def step(self, absolute_action):
                action = np.asarray(absolute_action)
                self.step_index += 1
                self.robot_state[:6] = action[:6]
                self.robot_state[-1] = action[6]
                self.completed = (
                    {"turn_on_lightbulb"}
                    if np.isclose(action[0], 10.0)
                    else set()
                )
                return self._observation(), self.info()

        runtime = TransientRuntime()
        engine = ReplayEngine(runtime, transition_frames=2, settle_frames=1)
        transient = np.vstack([_actions(1.0, 10.0), _actions(1.0, 1.0)[-1]])
        with self.assertRaisesRegex(ValueError, "direct turn_on_lightbulb"):
            engine.render_branch(
                robot_obs=np.r_[np.zeros(14), 1.0],
                scene_obs=np.zeros(24),
                order=("turn_on_lightbulb", "push_red_block_right"),
                actions_by_task={
                    "turn_on_lightbulb": transient,
                    "push_red_block_right": _actions(2.0, 20.0),
                },
            )

    def test_candidate_scan_returns_structured_fail_closed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            _write_synthetic_dataset(dataset)
            candidates = list(enumerate_candidates(dataset, max_source_gap_frames=20))
            with self.assertRaises(InsufficientCandidatesError) as raised:
                generate_first_n(
                    dataset_root=dataset,
                    output_root=root / "output",
                    candidates=candidates,
                    count=1,
                    pipeline_commit=COMMIT,
                    transition_frames=2,
                    settle_frames=1,
                    runtime_factory=lambda _split, _egl, _verify: FakeRuntime(),
                )
            report = raised.exception.report
            self.assertEqual(report["accepted_count"], 0)
            self.assertEqual(report["rejected_count"], 1)
            self.assertIn(
                "direct turn_on_lightbulb", report["rejected"][0]["reason"]
            )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_end_to_end_packaging_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            output = root / "output"
            _write_synthetic_dataset(dataset, oracle_actions=True)
            candidates = list(enumerate_candidates(dataset, max_source_gap_frames=20))
            kwargs = {
                "dataset_root": dataset,
                "output_root": output,
                "candidates": candidates,
                "count": 1,
                "pipeline_commit": COMMIT,
                "transition_frames": 2,
                "settle_frames": 1,
                "verify_runtime_commit": False,
                "max_source_gap_frames": 20,
                "runtime_factory": lambda _split, _egl, _verify: FakeRuntime(),
            }
            report = generate_first_n(**kwargs)
            self.assertEqual(
                report["accepted"], ["S-269_temporal_rewrite_000000000"]
            )
            sample = output / "S-269_temporal_rewrite_000000000"
            validate_sample(sample, expected_commit=COMMIT)
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            simulator = metadata["optional"]["simulator"]
            self.assertEqual(
                simulator["calvin_env_commit_verification"],
                "development bypass; output is not formal evidence",
            )
            self.assertEqual(metadata["optional"]["generator"]["max_source_gap_frames"], 20)
            self.assertEqual(
                metadata["optional"]["raw_source"]["version_id"], RAW_VERSION_ID
            )
            self.assertEqual(metadata["pipeline"]["version"], PIPELINE_VERSION)

            resumed = generate_first_n(**kwargs, resume=True)
            self.assertEqual(
                resumed["accepted"], ["S-269_temporal_rewrite_000000000"]
            )
            with self.assertRaises(FileExistsError):
                generate_first_n(**kwargs)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_scaled_three_action_end_to_end_packaging_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            output = root / "output"
            _write_scaled_synthetic_dataset(dataset, oracle_actions=True)
            candidates = list(
                enumerate_scaled_candidates(
                    dataset,
                    actions_per_video=3,
                    scene_variants=2,
                    input_order_variants=2,
                    target_order_variants=3,
                    max_source_gap_frames=20,
                    max_candidates=12,
                )
            )
            kwargs = {
                "dataset_root": dataset,
                "output_root": output,
                "candidates": candidates,
                "count": 1,
                "pipeline_commit": COMMIT,
                "transition_frames": 2,
                "settle_frames": 1,
                "verify_runtime_commit": False,
                "max_source_gap_frames": 20,
                "runtime_factory": lambda _split, _egl, _verify: FakeRuntime(),
            }
            report = generate_scaled_first_n(**kwargs)
            self.assertEqual(report["accepted_count"], 1)
            sample = output / report["accepted"][0]
            validate_sample(sample, expected_commit=COMMIT)
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            rewrite = metadata["optional"]["temporal_rewrite"]
            self.assertEqual(rewrite["actions_per_video"], 3)
            self.assertEqual(len(rewrite["source_order"]), 3)
            self.assertNotEqual(rewrite["source_order"], rewrite["target_order"])
            self.assertEqual(
                rewrite["scale_parameters"],
                {
                    "actions_per_video": 3,
                    "scene_variants": 2,
                    "input_order_variants": 2,
                    "target_order_variants": 3,
                    "order_seed": 0,
                    "scene_seed": 0,
                    "max_source_gap_frames": 20,
                    "max_source_span_frames": None,
                },
            )
            self.assertEqual(
                rewrite["oracle"]["input"]["order"], rewrite["source_order"]
            )
            self.assertEqual(
                rewrite["oracle"]["target"]["order"], rewrite["target_order"]
            )

            resumed = generate_scaled_first_n(**kwargs, resume=True)
            self.assertEqual(resumed["accepted"], report["accepted"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_scaled_resume_preserves_previously_rejected_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            output = root / "output"
            _write_scaled_synthetic_dataset(dataset, oracle_actions=True)
            candidates = list(
                enumerate_scaled_candidates(
                    dataset,
                    actions_per_video=3,
                    scene_variants=2,
                    input_order_variants=2,
                    target_order_variants=3,
                    max_source_gap_frames=20,
                    max_candidates=12,
                )
            )
            unique_candidates = []
            seen_signatures: set[str] = set()
            for candidate in candidates:
                signature = action_order_signature(
                    candidate.input_order, candidate.target_order
                )
                if signature in seen_signatures:
                    continue
                seen_signatures.add(signature)
                unique_candidates.append(candidate)
            accepted_candidates = [
                unique_candidates[1],
                unique_candidates[2],
                unique_candidates[-1],
            ]
            created_runtimes: list[FakeRuntime] = []

            def runtime_factory(_split, _egl, _verify):
                runtime = FakeRuntime()
                created_runtimes.append(runtime)
                return runtime

            kwargs = {
                "dataset_root": dataset,
                "output_root": output,
                "count": 3,
                "pipeline_commit": COMMIT,
                "transition_frames": 2,
                "settle_frames": 1,
                "verify_runtime_commit": False,
                "max_source_gap_frames": 20,
                "runtime_factory": runtime_factory,
            }
            initial = generate_scaled_first_n(
                **kwargs,
                candidates=accepted_candidates,
            )
            expected = [candidate.sample_id for candidate in accepted_candidates]
            self.assertEqual(initial["accepted"], expected)
            self.assertEqual(len(created_runtimes), 3)

            before = sorted(path.name for path in output.iterdir() if path.is_dir())
            created_runtimes.clear()
            resumed = generate_scaled_first_n(
                **kwargs,
                candidates=candidates,
                resume=True,
            )
            after = sorted(path.name for path in output.iterdir() if path.is_dir())
            self.assertEqual(resumed["accepted"], expected)
            self.assertEqual(before, after)
            self.assertEqual(created_runtimes, [])
            self.assertEqual(
                [row["candidate_index"] for row in resumed["resume_skipped"]],
                [
                    candidate.index
                    for candidate in candidates
                    if candidate.index < accepted_candidates[-1].index
                    and candidate not in accepted_candidates
                ],
            )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_scaled_generation_skips_duplicate_action_and_order_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            output = root / "output"
            _write_scaled_synthetic_dataset(dataset, oracle_actions=True)
            candidates = list(
                enumerate_scaled_candidates(
                    dataset,
                    actions_per_video=3,
                    scene_variants=2,
                    input_order_variants=2,
                    target_order_variants=3,
                    max_source_gap_frames=20,
                    max_candidates=12,
                )
            )
            by_signature: dict[str, list] = {}
            for candidate in candidates:
                signature = action_order_signature(
                    candidate.input_order, candidate.target_order
                )
                by_signature.setdefault(signature, []).append(candidate)
            duplicate_group = next(
                group for group in by_signature.values() if len(group) >= 2
            )
            first, duplicate = duplicate_group[:2]
            distinct = next(
                candidate
                for candidate in candidates
                if action_order_signature(
                    candidate.input_order, candidate.target_order
                )
                != action_order_signature(first.input_order, first.target_order)
            )
            created_runtimes: list[FakeRuntime] = []

            def runtime_factory(_split, _egl, _verify):
                runtime = FakeRuntime()
                created_runtimes.append(runtime)
                return runtime

            report = generate_scaled_first_n(
                dataset_root=dataset,
                output_root=output,
                candidates=[first, duplicate, distinct],
                count=2,
                pipeline_commit=COMMIT,
                transition_frames=2,
                settle_frames=1,
                verify_runtime_commit=False,
                max_source_gap_frames=20,
                runtime_factory=runtime_factory,
            )
            self.assertEqual(report["accepted_count"], 2)
            self.assertEqual(len(created_runtimes), 2)
            self.assertEqual(report["semantic_duplicates_skipped_count"], 1)
            skipped = report["semantic_duplicates_skipped"][0]
            self.assertEqual(skipped["candidate_id"], duplicate.candidate_id)
            self.assertEqual(skipped["existing_sample_id"], first.sample_id)
            metadata_paths = sorted(output.glob("*/metadata.json"))
            self.assertEqual(
                validate_metadata_set(
                    metadata_paths, expected_commit=COMMIT
                )["metadata_count"],
                2,
            )

    def test_metadata_set_rejects_duplicate_action_and_order_semantics(self):
        source_order = ["turn_on_lightbulb", "push_red_block_right"]
        target_order = ["push_red_block_right", "turn_on_lightbulb"]
        oracle = {
            "valid": True,
            "input": {"order": source_order},
            "target": {"order": target_order},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_paths = []
            for index in range(2):
                metadata = build_metadata(
                    sample_id=f"S-269_temporal_rewrite_{index:09d}",
                    source_split="training",
                    candidate_id=f"candidate-{index:016d}",
                    input_probe=PROBE,
                    target_probe=PROBE,
                    pipeline_commit=COMMIT,
                    optional={
                        "temporal_rewrite": {
                            "source_order": source_order,
                            "target_order": target_order,
                            "relationship": "independent",
                            "oracle": oracle,
                        }
                    },
                )
                sample = root / metadata["sample_id"]
                sample.mkdir()
                metadata_path = sample / "metadata.json"
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
                metadata_paths.append(metadata_path)
            with self.assertRaisesRegex(
                ValueError, "duplicate action-order semantic signature"
            ):
                validate_metadata_set(metadata_paths, expected_commit=COMMIT)

    def test_metadata_prompt_and_four_file_contract(self):
        oracle = {
            "valid": True,
            "input": {"order": ["turn_on_lightbulb", "push_red_block_right"]},
            "target": {"order": ["push_red_block_right", "turn_on_lightbulb"]},
        }
        optional = {
            "temporal_rewrite": {
                "source_order": ["turn_on_lightbulb", "push_red_block_right"],
                "target_order": ["push_red_block_right", "turn_on_lightbulb"],
                "relationship": "independent",
                "oracle": oracle,
            }
        }
        metadata = build_metadata(
            sample_id="S-269_temporal_rewrite_000000000",
            source_split="training",
            candidate_id="candidate-0000000000000000",
            input_probe=PROBE,
            target_probe=PROBE,
            pipeline_commit=COMMIT,
            optional=optional,
        )
        validate_metadata(
            metadata,
            sample_id="S-269_temporal_rewrite_000000000",
            expected_commit=COMMIT,
            require_1_2=True,
        )
        validate_shared_metadata(
            metadata,
            sample_id="S-269_temporal_rewrite_000000000",
            expected_commit=COMMIT,
            require_1_2=True,
        )
        self.assertEqual(
            metadata["optional"]["raw_source"]["version_id"], RAW_VERSION_ID
        )
        rewrite = metadata["optional"]["temporal_rewrite"]
        self.assertEqual(
            rewrite["semantic_order_signature_sha256"],
            action_order_signature(rewrite["source_order"], rewrite["target_order"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "S-269_temporal_rewrite_000000000"
            sample.mkdir()
            (sample / "input_video.mp4").write_bytes(b"input")
            (sample / "target_video.mp4").write_bytes(b"target")
            (sample / "prompt.txt").write_text(
                prompt_for_tasks("turn_on_lightbulb", "push_red_block_right"),
                encoding="utf-8",
            )
            (sample / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            self.assertTrue(
                validate_sample(sample, expected_commit=COMMIT, probe_media=False)["valid"]
            )
            (sample / "debug.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly four"):
                validate_sample(sample, expected_commit=COMMIT, probe_media=False)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_encoder_outputs_contract_media(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.mp4"
            frames = [np.full((16, 16, 3), index * 10, dtype=np.uint8) for index in range(8)]
            encode_video(frames, path, fps=30)
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
