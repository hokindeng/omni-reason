from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.pipeline.config import (
    FPS,
    MAX_SELECTED_SNAPSHOTS,
    MIN_SEGMENT_SNAPSHOTS,
    MIN_SNAPSHOTS,
)
from src.pipeline.media import BACKGROUND, render_frame, scene_geometry
from src.pipeline.source import Snapshot, load_inventory, selected_segments


def _trajectory(length: int) -> list[SimpleNamespace]:
    return [SimpleNamespace(frame_number=index) for index in range(length)]


class DurationContractTest(unittest.TestCase):
    def test_minimum_trajectory_produces_four_second_sides(self) -> None:
        input_segment, target_segment = selected_segments(
            _trajectory(MIN_SNAPSHOTS), MAX_SELECTED_SNAPSHOTS
        )
        self.assertEqual(len(input_segment), MIN_SEGMENT_SNAPSHOTS)
        self.assertEqual(len(target_segment), MIN_SEGMENT_SNAPSHOTS)
        self.assertEqual(len(input_segment) / FPS, 4.0)
        self.assertEqual(len(target_segment) / FPS, 4.0)

    def test_long_trajectory_is_capped_at_eight_seconds_per_side(self) -> None:
        input_segment, target_segment = selected_segments(
            _trajectory(113), MAX_SELECTED_SNAPSHOTS
        )
        self.assertEqual(len(input_segment), 24)
        self.assertEqual(len(target_segment), 24)
        self.assertEqual(len(input_segment) / FPS, 8.0)
        self.assertEqual(len(target_segment) / FPS, 8.0)
        self.assertLess(input_segment[-1].frame_number, target_segment[0].frame_number)

    def test_short_trajectory_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 12 snapshots"):
            selected_segments(_trajectory(MIN_SNAPSHOTS - 1), MAX_SELECTED_SNAPSHOTS)

    def test_superseded_inventory_contract_is_rejected(self) -> None:
        inventory = {
            "schema": "task598-source-inventory/1",
            "minimum_snapshots": 16,
            "minimum_segment_motion_A": 0.01,
            "candidates": [],
            "rejected_counts": {},
            "source_archive_sha256": "0" * 64,
            "inventory_sha256": "0" * 64,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "snapshot contract is stale"):
                load_inventory(path)

    def test_render_has_no_burned_in_text_panels(self) -> None:
        snapshot = Snapshot(
            frame_number=0,
            shard=0,
            row=0,
            reference_energy=0.0,
            energy=0.0,
            positions=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            symbols=("C", "O"),
            tags=np.asarray([2, 0]),
            cell=np.eye(3),
        )
        center, span = scene_geometry([snapshot])
        frame = render_frame(snapshot, center=center, span=span)
        background = np.asarray(BACKGROUND)
        self.assertTrue(np.all(frame[16:72, 18:-18] == background))
        self.assertTrue(np.all(frame[-32:, :240] == background))


if __name__ == "__main__":
    unittest.main()
