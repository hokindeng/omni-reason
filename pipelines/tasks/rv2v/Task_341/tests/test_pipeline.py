from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import h5py
from PIL import Image

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample_directory
from src.pipeline import full_raw, generator, render


class Task341PipelineTest(unittest.TestCase):
    def test_full_raw_duplicate_role_is_explicit_rejection(self) -> None:
        candidate = {
            "candidate_index": 0,
            "lab": "TEST",
            "metadata_candidates": [{"name": "one"}, {"name": "two"}],
            "trajectory_h5_candidates": [{"name": "trajectory.h5"}],
            "plain_mp4_candidates": [],
        }
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(
            full_raw.EpisodeRejected
        ) as raised:
            full_raw.resolve_source(candidate, Path(temporary))
        self.assertEqual(raised.exception.reason, "metadata_count_not_one")

    def test_full_raw_causal_alignment_uses_absolute_error_for_color(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trajectory.h5"
            count = 20
            command = np.zeros((count, 7), dtype=float)
            measured = np.tile(np.asarray([-0.01, 0.04, -0.08, 0.02, -0.05, 0.07, -0.03]), (count, 1))
            with h5py.File(path, "w") as handle:
                handle["action/joint_position"] = command
                handle["action/gripper_position"] = np.zeros(count)
                handle["observation/robot_state/joint_positions"] = measured
                handle["observation/robot_state/gripper_position"] = np.full(count, -0.08)
                handle["observation/timestamp/control/control_start"] = np.arange(count) * 10
                handle["observation/timestamp/robot_state/read_end"] = np.arange(count) * 10 + 1
                handle["observation/timestamp/cameras/CAM_estimated_capture"] = np.arange(count) * 10 + 5
            with patch.object(render, "FRAME_COUNT", 10):
                signals, audit = full_raw.load_aligned_signals(path, "CAM")
                start, magnitude = full_raw.select_episode_window(signals)
            self.assertEqual(start, 0)
            self.assertEqual(audit["causally_aligned_frames"], count)
            self.assertTrue(magnitude["monotonic"])
            self.assertAlmostEqual(signals["signed_error"][0, 2], 0.08)
            self.assertAlmostEqual(signals["signed_error"][0, 5], -0.07)
            self.assertEqual(signals["channel_severity"][0, 2], 2)
            self.assertEqual(signals["channel_severity"][0, 5], 2)

    def test_frozen_plan_uses_eight_distinct_episodes(self) -> None:
        self.assertEqual(len(generator.EPISODE_INDICES), 8)
        self.assertEqual(len(set(generator.EPISODE_INDICES)), 8)
        self.assertEqual(generator.EPISODE_INDICES, [0, 1, 2, 3, 4, 7, 8, 10])

    def test_prompt_v4_is_concise_natural_and_information_complete(self) -> None:
        prompt = (ROOT / "prompt_v4.txt").read_text(encoding="utf-8")
        self.assertLessEqual(len(prompt.split()), 130)
        self.assertIn("RGB-only Input", prompt)
        self.assertIn("synchronized telemetry Reference", prompt)
        self.assertIn("only source of command and measured values", prompt)
        self.assertIn("style Reference only for formatting", prompt)
        self.assertIn("signed ERR as command minus measured", prompt)
        self.assertIn("green at or below 0.025", prompt)
        self.assertIn("red above 0.060", prompt)
        self.assertIn("Ignore sign for color", prompt)
        self.assertIn("Do not add overall severity", prompt)
        self.assertNotIn("960", prompt)
        self.assertNotIn("15 FPS", prompt)
        self.assertNotIn("Follow this annotation format", prompt)
        self.assertNotIn("Do not add captions", prompt)

    def test_v4_contract_has_two_reference_roles_and_fixed_thresholds(self) -> None:
        spec = json.loads((ROOT / "annotation_spec_v4.json").read_text(encoding="utf-8"))
        self.assertEqual(render.CHART_HEIGHT, 288)
        self.assertTrue(spec["information_contract"]["target_is_uniquely_determined"])
        self.assertEqual(len(spec["references"]), 2)
        self.assertEqual(spec["references"][0]["role"], "same_sample_time_aligned_data")
        self.assertEqual(spec["references"][1]["role"], "synthetic_style_and_fixed_thresholds")
        self.assertGreaterEqual(spec["typography"]["minimum_video_text_px"], 17)
        self.assertEqual(spec["charts"]["command_style"]["width_px"], 4)
        self.assertEqual(spec["charts"]["measured_style"]["width_px"], 3)
        self.assertEqual(
            spec["charts"]["magnitude_color"]["encodings"],
            ["panel_border_3px", "error_text_color"],
        )
        self.assertEqual(
            spec["charts"]["magnitude_color"]["threshold_scope"],
            "fixed_task_wide_explicit_per_channel",
        )
        thresholds = spec["charts"]["magnitude_color"]["per_channel_thresholds"]
        self.assertEqual(set(thresholds), set(render.CHANNEL_NAMES))
        self.assertTrue(all(value == {"small_max": 0.025, "medium_max": 0.06}
                            for value in thresholds.values()))
        self.assertFalse(spec["charts"]["magnitude_color"]["sign_affects_color"])
        self.assertEqual(
            spec["charts"]["error_text"]["unit_display"],
            "prompt_and_metadata_only",
        )
        self.assertIn("technical_footer", spec["target_overlay"]["hide"])
        self.assertFalse(spec["charts"]["overall_severity"]["displayed"])
        self.assertEqual(spec["input_overlay"]["show"], [])

    def test_magnitude_color_is_sign_independent_and_monotonic(self) -> None:
        signed = np.asarray([-0.145, -0.060, -0.039, 0.012, 0.050, 0.080, 0.145])
        magnitude = np.round(np.abs(signed), 3)
        severity = render.classify_magnitude(magnitude)
        self.assertEqual(severity[0], severity[-1])
        order = np.argsort(magnitude)
        self.assertTrue(np.all(np.diff(severity[order]) >= 0))
        self.assertGreater(severity[0], severity[2])
        np.testing.assert_array_equal(
            render.classify_magnitude(np.asarray([0.025, 0.026, 0.060, 0.061])),
            np.asarray([0, 1, 1, 2]),
        )

    def test_style_reference_is_deterministic_and_has_no_droid_frame(self) -> None:
        first = render.compose_reference_frame(12)
        second = render.compose_reference_frame(12)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (720, 960, 3))
        self.assertGreater(len(np.unique(first.reshape(-1, 3), axis=0)), 10)

    def test_input_is_rgb_only_with_no_chart_pixels(self) -> None:
        source = np.full((180, 320, 3), 127, dtype=np.uint8)
        signals = {
            "command": np.zeros((1, 8)), "measured": np.zeros((1, 8)),
            "signed_error": np.zeros((1, 8)), "channel_severity": np.zeros((1, 8), dtype=int),
        }
        with patch.object(render, "COMMAND_START", 0):
            frame = render.compose_frame(
                source, 0, signals, np.asarray([[-1.0, 1.0]] * 8), target=False
            )
        self.assertEqual(frame.shape, (720, 960, 3))
        self.assertEqual(len(np.unique(frame[:render.CHART_HEIGHT].reshape(-1, 3), axis=0)), 1)
        self.assertGreater(frame[render.CHART_HEIGHT:].mean(), 0)

    def test_render_source_omits_reviewer_rejected_annotations(self) -> None:
        source = (ROOT / "src" / "pipeline" / "render.py").read_text(encoding="utf-8")
        for rejected in (
            "DROID RLDS",
            "REAL DROID exterior2 RGB step",
            '"CMD"',
            "history_strip",
            "e={error_value:+.3f} {unit}",
            "STYLE ONLY —",
        ):
            self.assertNotIn(rejected, source)

    def test_synthetic_generation_and_zero_write_resume(self) -> None:
        jpeg_buffer = io.BytesIO()
        Image.fromarray(np.full((180, 320, 3), 90, dtype=np.uint8)).save(jpeg_buffer, "JPEG")
        jpeg = jpeg_buffer.getvalue()
        steps = []
        for index in range(5):
            joint = np.linspace(0.0, 0.6, 7, dtype=np.float32) + index * 0.02
            steps.append({
                "language_instruction": b"synthetic test",
                "action_dict": {
                    "joint_position": joint,
                    "gripper_position": np.float32(index / 4),
                },
                "observation": {
                    "joint_position": joint - np.asarray(
                        [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.09], dtype=np.float32
                    ),
                    "gripper_position": np.float32(max(0, index - 1) / 4),
                    "exterior_image_2_left": jpeg,
                },
            })
        episode = {"episode_metadata": {"file_path": (
            b"/test/r2d2-data-full/TEST/success/2026-08-26/"
            b"Wed_Aug_26_00:00:00_2026/trajectory.h5"
        )}}
        commit = "1" * 40
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task_root = root / "task"
            output_root = root / "output"
            task_root.mkdir()
            (task_root / "prompt_v4.txt").write_text((ROOT / "prompt_v4.txt").read_text())
            (task_root / "annotation_spec_v4.json").write_text(
                (ROOT / "annotation_spec_v4.json").read_text()
            )
            (task_root / "source_manifests").mkdir()
            (task_root / "source_manifests" / generator.PILOT_REPORT_NAME).write_text(
                json.dumps({"status": "PASS"})
            )
            inventory = {"objects": []}
            timestamp_pilot = {"status": "PASS"}
            alignment = {
                "rgb_step_index": np.asarray([1, 2, 3, 4]),
                "command_step_index": np.asarray([0, 1, 2, 3]),
                "measured_step_index": np.asarray([0, 1, 2, 3]),
                "camera_after_command_ms": np.asarray([10, 10, 10, 10]),
                "camera_after_measurement_ms": np.asarray([5, 5, 5, 5]),
            }
            alignment_audit = {
                "raw_uuid": "TEST+synthetic",
                "camera_serial": "test-camera",
                "rlds_steps": 5,
                "raw_h5_steps": 5,
                "rlds_raw_low_dim_max_abs_difference": {
                    "command_joint": 0.0, "command_gripper": 0.0,
                    "measured_joint": 0.0, "measured_gripper": 0.0,
                },
                "rgb_minus_command_index": {"1": 4},
                "rgb_minus_measured_index": {"1": 4},
                "camera_after_command_ms": {"min": 10.0, "p50": 10.0, "p95": 10.0, "max": 10.0},
                "camera_after_measurement_ms": {"min": 5.0, "p50": 5.0, "p95": 5.0, "max": 5.0},
                "source_objects": [],
            }
            with patch.object(
                generator, "verify_source", return_value=(inventory, timestamp_pilot)
            ), patch.object(
                generator, "load_physical_alignment", return_value=(alignment, alignment_audit)
            ), patch.object(
                render, "load_episode", return_value=(episode, steps)
            ), patch.object(render, "FRAME_COUNT", 3), patch.object(render, "TRACE_FRAMES", 3):
                first = generator.generate(
                    root / "raw", root / "raw-timestamps", output_root, commit, task_root, [0]
                )
                second = generator.generate(
                    root / "raw", root / "raw-timestamps", output_root, commit, task_root, [0]
                )
            self.assertEqual(first["results"][0]["status"], "written")
            self.assertEqual(second["results"][0]["status"], "skipped")
            sample = output_root / f"{generator.TASK_PREFIX}_000000001"
            validate_sample_directory(sample, expected_commit=commit)
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], "1.0")
            self.assertTrue(metadata["optional"]["raw_physical_timestamp_certificate"])
            self.assertTrue(metadata["optional"]["alignment_is_causal_no_future"])
            self.assertEqual(metadata["optional"]["prompt_version"], "4.0")
            self.assertEqual(metadata["optional"]["annotation_spec_version"], "4.0")
            self.assertTrue(metadata["optional"]["magnitude_color_audit"]["monotonic"])
            self.assertTrue(metadata["optional"]["magnitude_color_audit"]["sign_ignored"])
            self.assertEqual(sum(metadata["optional"]["magnitude_color_panel_counts"].values()), 24)
            self.assertEqual(metadata["optional"]["render_audit"]["source_unique_frames"], 1)
            self.assertEqual(
                metadata["optional"]["render_audit"]["raw_input_chart_band_max_unique_colors"],
                1,
            )
            self.assertTrue(
                metadata["optional"]["render_audit"]["model_visible_telemetry_reference"]
            )
            self.assertEqual(
                metadata["optional"]["render_audit"]["raw_bottom_rgb_mae_input_vs_target"],
                0.0,
            )
            self.assertEqual(
                [asset["path"] for asset in metadata["reference"]["assets"]],
                ["reference/01_synchronized_telemetry.mp4", "reference/02_annotation_style.mp4"],
            )


if __name__ == "__main__":
    unittest.main()
