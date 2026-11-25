from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.pipeline.contract import (
    DEPTH_COLORMAP,
    DEPTH_COLOR_LEGEND,
    EVENT_WINDOW_US,
    FRAME_COUNT,
    TimestampRecord,
    build_alignment,
    build_sequence_window_census,
    depth_raw_sha256,
    event_slice_bounds,
    frozen_contract,
    media_role_bindings,
    nearest_indices,
    prompt_bytes,
    prompt_digest,
    render_depth_frame,
    render_event_frame,
    seconds_text_to_microseconds,
    validate_frame_event_membership,
)


class ContractTests(unittest.TestCase):
    task_root = Path(__file__).resolve().parents[1]

    def records(self, count: int, *, start: int = 1_000_000, step: int = 66_667):
        return [
            TimestampRecord(index, f"{(start + index * step) / 1_000_000:.6f}", start + index * step)
            for index in range(count)
        ]

    def test_decimal_timestamp_and_nearest_tie_are_deterministic(self):
        self.assertEqual(seconds_text_to_microseconds("1717614391.533204"), 1717614391533204)
        self.assertEqual(nearest_indices([0, 10, 20], [5, 16]).tolist(), [0, 2])

    def test_alignment_is_exact_81_frame_bijection(self):
        depth = self.records(100)
        rgb = self.records(100, start=1_001_000)
        rows = build_alignment(
            depth,
            rgb,
            depth_start_index=9,
            event_start_us=0,
            event_end_us=10_000_000,
        )
        self.assertEqual(len(rows), FRAME_COUNT)
        self.assertEqual([row.depth_index for row in rows], list(range(9, 90)))
        self.assertEqual(len({row.rgb_index for row in rows}), FRAME_COUNT)
        self.assertTrue(all(row.event_end_us_exclusive == row.depth_timestamp_us for row in rows))

    def test_repeated_rgb_join_is_rejected(self):
        depth = self.records(100, step=10_000)
        rgb = self.records(100, step=66_667)
        with self.assertRaisesRegex(ValueError, "repeats"):
            build_alignment(
                depth,
                rgb,
                depth_start_index=9,
                event_start_us=0,
                event_end_us=10_000_000,
            )

    def test_no_future_event_upper_bound(self):
        events = np.asarray([0, 66_667, 99_999, 100_000, 100_001], dtype=np.int64)
        left, right = event_slice_bounds(events, 66_667, 100_000)
        self.assertEqual(events[left:right].tolist(), [66_667, 99_999])
        depth = self.records(81, start=100_000)
        rgb = self.records(81, start=100_000)
        rows = build_alignment(
            depth,
            rgb,
            depth_start_index=0,
            event_start_us=0,
            event_end_us=10_000_000,
        )
        bounds = validate_frame_event_membership(
            np.arange(0, 6_000_000, 1_000, dtype=np.int64), rows
        )
        self.assertEqual(len(bounds), FRAME_COUNT)

    def test_event_render_has_fixed_nonadaptive_count_clip(self):
        x = np.asarray([1] * 20 + [2] * 4)
        y = np.asarray([1] * 24)
        p = np.asarray([1] * 20 + [0] * 4)
        frame = render_event_frame(x, y, p, width=4, height=3, clip_count=8)
        self.assertEqual(frame[1, 1].tolist(), [255, 0, 0])
        self.assertEqual(frame[1, 2].tolist(), [0, 0, 128])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            render_event_frame(np.asarray([4]), np.asarray([0]), np.asarray([1]), width=4, height=3)
        with self.assertRaisesRegex(ValueError, "polarity"):
            render_event_frame(np.asarray([0]), np.asarray([0]), np.asarray([2]), width=4, height=3)

    def test_depth_render_and_hash_are_fixed_physical_contract(self):
        depth = np.asarray([[0, 200, 525, 850, 1175, 1500, 1501, 65535]], dtype=np.uint16)
        rendered, facts = render_depth_frame(depth)
        self.assertEqual(rendered.shape, (1, 8, 3))
        self.assertTrue(np.all(rendered[0, [0, 6, 7]] == 0))
        self.assertEqual(facts["invalid_pixels"], 3)
        self.assertEqual(facts["invalid_rgb_hex"], "#000000")
        self.assertEqual(facts["raw_little_endian_sha256"], depth_raw_sha256(depth))
        self.assertEqual(
            rendered[0, 1:6].tolist(),
            [
                [48, 18, 59],
                [40, 188, 235],
                [164, 252, 60],
                [251, 129, 34],
                [122, 4, 3],
            ],
        )
        self.assertEqual(
            facts["color_legend"],
            [
                {"depth_mm": depth_mm, "lut_index": lut_index, "rgb_hex": rgb_hex}
                for depth_mm, lut_index, rgb_hex in DEPTH_COLOR_LEGEND
            ],
        )
        self.assertIn("200 mm", DEPTH_COLORMAP)
        self.assertFalse(frozen_contract()["depth"]["adaptive_normalization"])

    def test_census_uses_declared_span_not_last_observed_event(self):
        count = 100
        depth = np.arange(count, dtype=np.int64) * 66_667 + 1_000_000
        rgb = depth + 1_000
        windows = build_sequence_window_census(
            sequence_key="Session_01/activity",
            depth_timestamps_us=depth,
            rgb_timestamps_us=rgb,
            event_counts=np.full(count, 10, dtype=np.int64),
            event_start_us=0,
            event_end_us_exclusive=10_000_000,
            depth_invalid_ratios=np.zeros(count),
            rgb_motion_scores=np.ones(count),
        )
        self.assertEqual(len(windows), count - FRAME_COUNT + 1)

    def test_census_excludes_any_window_overlapping_publisher_defect(self):
        count = 100
        depth = np.arange(count, dtype=np.int64) * 66_667 + 1_000_000
        rgb = depth + 1_000
        with self.assertRaisesRegex(ValueError, "cannot form"):
            build_sequence_window_census(
                sequence_key="Session_01/activity",
                depth_timestamps_us=depth,
                rgb_timestamps_us=rgb,
                event_counts=np.full(count, 10, dtype=np.int64),
                event_start_us=0,
                event_end_us_exclusive=10_000_000,
                depth_invalid_ratios=np.zeros(count),
                rgb_motion_scores=np.ones(count),
                defect_intervals_us=[(0, 10_000_000)],
            )

    def test_prompt_digest_binds_exact_lf_terminated_prompt(self):
        self.assertTrue(prompt_bytes().endswith(b"\n"))
        self.assertEqual(len(prompt_digest()), 64)
        prompt = prompt_bytes().decode("utf-8")
        for depth_mm, lut_index, rgb_hex in DEPTH_COLOR_LEGEND:
            self.assertIn(f"{depth_mm} mm = LUT {lut_index} / {rgb_hex}", prompt)
        self.assertIn("#000000", prompt)
        self.assertIn("without adaptive normalization or depth completion", prompt)
        self.assertEqual((self.task_root / "prompt_v3.txt").read_bytes(), prompt_bytes())
        self.assertIn("from the RGB video", prompt)
        self.assertIn("paired event stream only as the declared reference", prompt)
        self.assertNotIn("paired RGB stream only as the declared reference", prompt)

    def test_versioned_design_contract_matches_executable_contract(self):
        design = json.loads((self.task_root / "design/gate-b-contract-v4.json").read_text())
        executable = frozen_contract()
        self.assertEqual(design["sample"]["prompt"], executable["prompt"])
        self.assertEqual(design["depth"]["color_legend"], executable["depth"]["color_legend"])
        self.assertEqual(design["depth"]["invalid_rgb_hex"], "#000000")
        self.assertEqual(design["sample"]["media_roles"], media_role_bindings())
        self.assertEqual(executable["media_roles"], media_role_bindings())
        self.assertEqual(design["task"]["pipeline_version"], executable["pipeline_version"])
        self.assertEqual(
            design["source_activity_mapping"], executable["source_activity_mapping"]
        )


if __name__ == "__main__":
    unittest.main()
