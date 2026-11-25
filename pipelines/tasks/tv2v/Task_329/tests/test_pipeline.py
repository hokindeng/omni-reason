from __future__ import annotations

import json
import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TASK_ROOT = (
    Path(__file__).resolve().parents[1]
)
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (
    ARCHIVES, EXPECTED_CANDIDATES, EXPECTED_REAL_CANDIDATES,
    DECODED_DIFFERENCE_CHANNEL_THRESHOLD, DECODED_DIFFERENCE_MAX_FRACTION,
    ENCODER_MACRO_BLOCK_SIZE, EXPECTED_SYNTHETIC_CANDIDATES, PROMPT,
    MIN_VISUAL_ARROW_LENGTH,
    RAW_ARCHIVE_BYTES, SOURCE_RELEASE_DIRECTORY, SOURCE_REVISION,
    TRACKING_DIFFERENCE_THRESHOLD, TRACKING_MIN_PIXELS, TRACKING_MOTION_WINDOW,
    TRACKING_SMOOTHING_PASSES, VISUAL_DIRECTION_WINDOW, ZERO_VECTOR_EPSILON,
    ArchiveSpec,
)
from src.pipeline.motion import (
    aligned_position_indices, finite_differences, finite_differences_at_times,
    friction_level, local_polynomial_motion, smooth_points, uniform_indices,
)
from src.pipeline.sources import candidates_for_archive, select_ordinals
from src.pipeline.video import (
    CYAN, MAGENTA, _arrow, _difference_mask, _track_object_motion,
    _preserve_resolved_clip_vectors, _visual_vectors, render_pair,
)
from scripts.generate import verify_formal_source_manifest


class Task329ContractTests(unittest.TestCase):
    def test_dependency_lock_matches_direct_surface(self) -> None:
        requirements = set(
            (TASK_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        )
        lock = (TASK_ROOT / "requirements.lock.txt").read_text(encoding="utf-8").splitlines()
        self.assertTrue(requirements.issubset(set(lock)))
        self.assertEqual(lock, sorted(lock, key=str.lower))
        self.assertTrue(all("==" in line for line in lock))

    def test_formal_source_manifest_rejects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "task"
            root.mkdir()
            source = root / "source.txt"
            source.write_text("fixed\n", encoding="utf-8")
            unsigned = {
                "schema_version": "tv2v-source-bundle/1",
                "producing_commit": "a" * 40,
                "task_root": "pipelines/not_ready/Task_329_example",
                "task_tree_sha256": "b" * 64,
                "files": [{
                    "path": "source.txt",
                    "bytes": source.stat().st_size,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                }],
            }
            manifest = {
                **unsigned,
                "manifest_digest": hashlib.sha256(
                    json.dumps(
                        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    ).encode("utf-8")
                ).hexdigest(),
            }
            manifest_path = Path(temporary) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            verify_formal_source_manifest(manifest_path, root, "a" * 40)
            source.write_text("drift\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_formal_source_manifest(manifest_path, root, "a" * 40)

    def test_upstream_download_path_is_revision_and_release_bound(self) -> None:
        self.assertEqual(SOURCE_REVISION, "3fde32f5467c04c1479b69c043648ad967ef4283")
        self.assertEqual(SOURCE_RELEASE_DIRECTORY, "video_zips/friction_absolute")

    def test_frozen_release_totals(self) -> None:
        self.assertEqual(len(ARCHIVES), 5)
        self.assertEqual(RAW_ARCHIVE_BYTES, 22_062_916_612)
        self.assertEqual(EXPECTED_SYNTHETIC_CANDIDATES, 10_589)
        self.assertEqual(EXPECTED_REAL_CANDIDATES, 49)
        self.assertEqual(EXPECTED_CANDIDATES, 10_638)
        self.assertEqual(sum(item.eligible_count for item in ARCHIVES), EXPECTED_CANDIDATES)

    def test_encoder_preserves_exact_640_by_360_geometry(self) -> None:
        self.assertEqual(ENCODER_MACRO_BLOCK_SIZE, 1)

    def test_decoded_difference_ignores_small_h264_noise(self) -> None:
        self.assertEqual(DECODED_DIFFERENCE_CHANNEL_THRESHOLD, 16)
        self.assertEqual(DECODED_DIFFERENCE_MAX_FRACTION, 0.15)

    def test_motion_tracking_parameters_are_frozen(self) -> None:
        self.assertEqual(TRACKING_DIFFERENCE_THRESHOLD, 24)
        self.assertEqual(TRACKING_MIN_PIXELS, 9)
        self.assertEqual(TRACKING_MOTION_WINDOW, 9)
        self.assertEqual(TRACKING_SMOOTHING_PASSES, 3)
        self.assertEqual(VISUAL_DIRECTION_WINDOW, 7)
        self.assertEqual(MIN_VISUAL_ARROW_LENGTH, 16.0)
        self.assertEqual(ZERO_VECTOR_EPSILON, 1e-12)

    def test_prompt_freezes_sliding_only_contract_without_sample_answer(self) -> None:
        for phrase in (
            "exactly 64 frames", "640x360", "first-to-last-frame duration",
            "cyan velocity arrow", "magenta acceleration arrow",
            "pixel-space estimates", "explicit V0 or A0 marker",
        ):
            self.assertIn(phrase, PROMPT)
        self.assertNotIn("anchor", PROMPT.lower())
        self.assertNotIn("attached", PROMPT.lower())
        self.assertNotIn("yellow", PROMPT.lower())
        self.assertNotIn("contact", PROMPT.lower())
        self.assertNotIn("rolling friction", PROMPT.lower())
        self.assertNotIn("0.333", PROMPT)

    def test_uniform_indices_include_endpoints_and_are_unique(self) -> None:
        indices = uniform_indices(200, 64)
        self.assertEqual((indices[0], indices[-1]), (0, 199))
        self.assertEqual(len(indices), len(set(indices)))
        with self.assertRaises(ValueError):
            uniform_indices(63, 64)

    def test_motion_derivatives_are_deterministic(self) -> None:
        velocity, acceleration = finite_differences([(0, 0), (1, 0), (2, 0)], 2.0)
        self.assertEqual(velocity, [(2.0, 0.0), (2.0, 0.0), (2.0, 0.0)])
        self.assertEqual(acceleration, [(0.0, 0.0)] * 3)

    def test_motion_uses_exact_nonuniform_source_times(self) -> None:
        velocity, _ = finite_differences_at_times([(0, 0), (1, 0), (3, 0)], [0, 1, 3])
        self.assertEqual(velocity, [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0)])

    def test_smoothed_local_motion_rejects_centroid_jitter(self) -> None:
        times = [index / 10.0 for index in range(21)]
        noisy = [
            (3.0 * time + (0.8 if index % 2 else -0.8), 12.0)
            for index, time in enumerate(times)
        ]
        _, raw_acceleration = finite_differences_at_times(noisy, times)
        smoothed = smooth_points(noisy, passes=3)
        velocity, acceleration = local_polynomial_motion(smoothed, times, window=9)
        self.assertGreater(max(abs(value[0]) for value in raw_acceleration), 100.0)
        self.assertLess(max(abs(value[0]) for value in acceleration[3:-3]), 1.0)
        self.assertTrue(all(value[0] > 2.5 for value in velocity[3:-3]))

    def test_tracking_anchor_stays_on_current_moving_object(self) -> None:
        rgb_frames: list[np.ndarray] = []
        red2_frames: list[np.ndarray] = []
        for index in range(15):
            rgb = np.zeros((80, 120, 3), dtype=np.uint8)
            red2 = rgb.copy()
            left = 15 + 3 * index
            red2[30:44, left:left + 18] = (220, 20, 20)
            red2[index % 4, 119 - index] = (255, 255, 255)
            rgb_frames.append(rgb)
            red2_frames.append(red2)
        times = [index / 10.0 for index in range(len(rgb_frames))]
        anchors, velocity, acceleration, masks, noise_floors = _track_object_motion(
            rgb_frames, red2_frames, times
        )
        for anchor, mask in zip(anchors, masks):
            self.assertTrue(mask[int(anchor[1]), int(anchor[0])])
        self.assertTrue(all(value[0] > 25.0 for value in velocity[3:-3]))
        self.assertLess(max(abs(value[1]) for value in velocity), 1e-9)
        self.assertLess(max(np.hypot(*value) for value in acceleration), 1e-9)
        self.assertGreater(noise_floors["acceleration"], 0.0)

    def test_subresolution_nonzero_motion_keeps_stable_direction(self) -> None:
        image_vectors = [(0.02, -0.02), (-0.02, 0.02), (0.01, -0.01)]
        semantic_vectors = [(0.001, 0.0)] * 3
        anchors = [(20.0, 30.0), (21.0, 30.0), (22.0, 30.0)]
        visual = _visual_vectors(
            image_vectors,
            semantic_vectors,
            anchors,
            confidence_floor=1.0,
            allow_net_displacement_fallback=True,
        )
        self.assertTrue(all(value[0] > 0.0 for value in visual))
        self.assertTrue(all(abs(value[1]) < 1e-12 for value in visual))

    def test_resolved_real_clip_preserves_nonzero_low_motion_frames(self) -> None:
        resolved = _preserve_resolved_clip_vectors(
            [(0.1, 0.0), (2.0, 0.0), (0.2, 0.0)], threshold=1.0
        )
        self.assertEqual(resolved, [(0.1, 0.0), (2.0, 0.0), (0.2, 0.0)])
        unresolved = _preserve_resolved_clip_vectors(
            [(0.1, 0.0), (0.2, 0.0), (0.0, 0.0)], threshold=1.0
        )
        self.assertEqual(unresolved, [(0.0, 0.0)] * 3)

    def test_nonzero_vector_draws_minimum_arrow_and_zero_is_labeled(self) -> None:
        font = ImageFont.load_default()
        nonzero = Image.new("RGB", (120, 80), (0, 0, 0))
        _arrow(
            ImageDraw.Draw(nonzero), (40.0, 40.0), (1e-8, 0.0), CYAN, 1.0,
            zero_label="V0", zero_label_offset=(5, -13), font=font,
        )
        cyan_pixels = np.argwhere(np.all(np.asarray(nonzero) == CYAN, axis=2))
        self.assertGreaterEqual(int(cyan_pixels[:, 1].max()) - 40, int(MIN_VISUAL_ARROW_LENGTH))

        zero = Image.new("RGB", (120, 80), (0, 0, 0))
        _arrow(
            ImageDraw.Draw(zero), (40.0, 40.0), (0.0, 0.0), MAGENTA, 0.0,
            zero_label="A0", zero_label_offset=(5, 3), font=font,
        )
        zero_pixels = np.asarray(zero)
        magenta_pixels = np.argwhere(
            (zero_pixels[:, :, 0] > 80) & (zero_pixels[:, :, 2] > 80)
        )
        self.assertGreater(int(magenta_pixels[:, 1].max()), 45)

    def test_difference_mask_removes_isolated_noise(self) -> None:
        rgb = np.zeros((60, 80, 3), dtype=np.uint8)
        red2 = rgb.copy()
        red2[20:35, 30:48] = (200, 0, 0)
        red2[1, 1] = (255, 255, 255)
        mask = _difference_mask(rgb, red2)
        self.assertFalse(mask[1, 1])
        self.assertTrue(mask[27, 39])

    def test_render_pair_contains_no_yellow_contact_overlay(self) -> None:
        rgb_frames = [np.zeros((90, 160, 3), dtype=np.uint8) for _ in range(64)]
        red2_frames: list[np.ndarray] = []
        for index, frame in enumerate(rgb_frames):
            red2 = frame.copy()
            left = 25 + index
            red2[35:55, left:left + 24] = (220, 20, 20)
            red2_frames.append(red2)
        with patch(
            "src.pipeline.video.decode_rgb",
            side_effect=[(rgb_frames, 30.0), (red2_frames, 30.0)],
        ):
            _, targets, diagnostics = render_pair(
                Path("rgb.mp4"), Path("red2.mp4"), 0.2, "medium", None
            )
        self.assertNotIn("contact_proxy", diagnostics)
        self.assertIn("motion_anchor_policy", diagnostics)
        self.assertEqual(diagnostics["velocity_arrow_frame_count"], 64)
        self.assertEqual(diagnostics["velocity_zero_marker_frame_count"], 0)
        self.assertEqual(diagnostics["acceleration_arrow_frame_count"], 0)
        self.assertEqual(diagnostics["acceleration_zero_marker_frame_count"], 64)
        self.assertIn("minimum_arrow_16px", diagnostics["motion_visualization_policy"])
        self.assertIn("clip_resolved_real_motion", diagnostics["motion_visualization_policy"])
        yellow = np.asarray([255, 220, 40], dtype=np.uint8)
        self.assertTrue(all(not np.any(np.all(frame == yellow, axis=2)) for frame in targets))

    def test_position_series_accepts_pinned_numeric_frame_map(self) -> None:
        from src.pipeline.motion import extract_position_series

        value = {
            "0": {"phase": "stabilization", "position": [1.0, 2.0, 3.0]},
            "1": {"phase": "sliding", "position": [4.0, 5.0, 6.0]},
        }
        self.assertEqual(extract_position_series(value), [(1.0, 2.0), (4.0, 5.0)])
        with self.assertRaises(ValueError):
            extract_position_series({"0": value["0"], "2": value["1"]})

    def test_position_timeline_endpoint_alignment_handles_one_frame_skew(self) -> None:
        selected = uniform_indices(199, 64)
        aligned = aligned_position_indices(199, 200, selected)
        self.assertEqual((aligned[0], aligned[-1]), (0, 199))
        self.assertEqual(len(aligned), 64)
        with self.assertRaises(ValueError):
            aligned_position_indices(199, 201, selected)

    def test_friction_bins_match_prompt(self) -> None:
        self.assertEqual(friction_level(0.099), "low")
        self.assertEqual(friction_level(0.10), "medium")
        self.assertEqual(friction_level(0.25), "high")
        self.assertEqual(friction_level(0.50), "very high")

    def test_selection_is_zero_based_unique_and_bounded(self) -> None:
        self.assertEqual(select_ordinals(10, [9, 0], None), [9, 0])
        self.assertEqual(select_ordinals(10, None, 2), [0, 1])
        with self.assertRaises(ValueError):
            select_ordinals(10, [1, 1], None)
        with self.assertRaises(ValueError):
            select_ordinals(10, [10], None)

    def test_synthetic_intersection_requires_all_five_members(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.zip"
            members = {
                "a_rgb.mp4": b"rgb", "a_red2.mp4": b"red", "a_meta.json": b"{}",
                "a_pos.json": b"[]", "a_edge_data.json": b"[]",
                "b_rgb.mp4": b"rgb", "b_red2.mp4": b"red", "b_meta.json": b"{}",
                "b_pos.json": b"[]",
            }
            with zipfile.ZipFile(path, "w") as archive:
                for name, payload in members.items():
                    archive.writestr(name, payload)
            spec = ArchiveSpec(path.name, "test", "synthetic", path.stat().st_size, "0" * 64,
                               9, 2, 2, 2, 2, 1, 1)
            records = candidates_for_archive(path, spec)
            self.assertEqual([record.source_key for record in records], ["a"])

    def test_real_intersection_requires_red2_and_uses_historical_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "real.zip"
            labels = {"a": {"gt_restitution": 0.143}, "b": {"gt_restitution": 0.333}}
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("set/a_rgb.mp4", b"rgb")
                archive.writestr("set/a_red2.mp4", b"red")
                archive.writestr("set/b_rgb.mp4", b"rgb")
                archive.writestr("set/bounce_analysis_results.json", json.dumps(labels))
            spec = ArchiveSpec(path.name, "test", "real", path.stat().st_size, "0" * 64,
                               4, 2, 1, 1, 0, 0, 1, 2)
            records = candidates_for_archive(path, spec)
            self.assertEqual([(row.source_key, row.friction_coefficient) for row in records], [("a", 0.143)])


if __name__ == "__main__":
    unittest.main()
