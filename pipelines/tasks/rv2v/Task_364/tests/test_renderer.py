from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.renderer import (
    first_observation_frames,
    render_overlay,
    render_query_reference,
    track_color,
)
from src.pipeline.source import Annotation


def row(frame: int, *, track: int = 7, left: int = 96) -> Annotation:
    return Annotation(frame, track, left, 96, 10, 10, 1, 1, 1)


class RendererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.blank = Image.new("RGB", (1024, 540), "white")

    def test_color_is_stable_and_sequence_scoped(self) -> None:
        self.assertEqual(track_color("M0101", 7), track_color("M0101", 7))
        self.assertNotEqual(track_color("M0101", 7), track_color("M0102", 7))

    def test_future_rows_do_not_change_current_frame(self) -> None:
        current = row(10)
        future = row(11, left=196)
        only_current = render_overlay(
            self.blank,
            sequence_id="M0101",
            frame_number=10,
            clip_start=1,
            frame_rows={10: {7: current}},
        )
        with_future = render_overlay(
            self.blank,
            sequence_id="M0101",
            frame_number=10,
            clip_start=1,
            frame_rows={10: {7: current}, 11: {7: future}},
        )
        self.assertEqual(only_current.tobytes(), with_future.tobytes())

    def test_reference_marks_each_track_only_at_first_clip_observation(self) -> None:
        first = row(10)
        later = row(11, left=196)
        frame_rows = {10: {7: first}, 11: {7: later}}
        first_frames = first_observation_frames(frame_rows)
        marked = render_query_reference(
            self.blank,
            sequence_id="M0101",
            frame_number=10,
            frame_rows=frame_rows,
            first_frames=first_frames,
        )
        unmarked = render_query_reference(
            self.blank,
            sequence_id="M0101",
            frame_number=11,
            frame_rows=frame_rows,
            first_frames=first_frames,
        )
        self.assertNotEqual(marked.tobytes(), self.blank.tobytes())
        self.assertEqual(unmarked.tobytes(), self.blank.tobytes())

    def test_reference_marker_and_target_box_use_same_track_color(self) -> None:
        current = row(10)
        frame_rows = {10: {7: current}}
        reference = render_query_reference(
            self.blank,
            sequence_id="M0101",
            frame_number=10,
            frame_rows=frame_rows,
            first_frames={7: 10},
        )
        target = render_overlay(
            self.blank,
            sequence_id="M0101",
            frame_number=10,
            clip_start=1,
            frame_rows=frame_rows,
        )
        expected = track_color("M0101", 7)
        self.assertEqual(reference.getpixel((100, 100)), expected)
        self.assertEqual(target.getpixel((100, 100)), expected)

    def test_missing_annotation_breaks_trail(self) -> None:
        old = row(10)
        current = row(12, left=196)
        rendered = render_overlay(
            self.blank,
            sequence_id="M0101",
            frame_number=12,
            clip_start=1,
            frame_rows={10: {7: old}, 12: {7: current}},
        )
        # Midpoint between the disconnected centers must remain untouched.
        self.assertEqual(rendered.getpixel((150, 100)), (255, 255, 255))

    def test_native_960_width_clips_overlay_without_resizing(self) -> None:
        frame = Image.new("RGB", (960, 540), "white")
        edge = Annotation(10, 7, 955, 96, 20, 10, 1, 1, 1)
        rendered = render_overlay(
            frame,
            sequence_id="M0901",
            frame_number=10,
            clip_start=1,
            frame_rows={10: {7: edge}},
        )
        self.assertEqual(rendered.size, (960, 540))
        self.assertNotEqual(rendered.getpixel((959, 95)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
