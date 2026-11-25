"""Deterministic tests for the Task_565 Gate B implementation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline.config import (
    BLANK_LEAD_FRAMES,
    DRAWING_FRAMES,
    FINAL_HOLD_FRAMES,
    FRAMES_PER_SAMPLE,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import Task565Pipeline
from src.pipeline.render import (
    normalized_strokes,
    progressive_schedule,
    reveal_events,
    stroke_event_count,
)
from src.pipeline.source import validate_drawing

COMMIT = "a" * 40


def fixture() -> dict:
    return {
        "key_id": "1234567890",
        "word": "test category",
        "recognized": False,
        "drawing": [
            [[10, 40, 80], [10, 20, 10], [100, 90, 80]],
            [[120], [80], [70]],
            [[30, 90], [120, 150], [60, 50]],
        ],
    }


def decoded_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AssertionError(f"unreadable test video: {path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


class Task565PipelineTest(unittest.TestCase):
    def test_accepts_nonmonotonic_timestamps_and_single_point_stroke(self) -> None:
        validate_drawing(fixture(), "test category")

    def test_rejects_fewer_than_two_complete_strokes(self) -> None:
        record = fixture()
        record["drawing"] = record["drawing"][:1]
        with self.assertRaisesRegex(ValueError, "at least two"):
            validate_drawing(record, "test category")

    def test_reverse_order_preserves_internal_direction(self) -> None:
        strokes = normalized_strokes(fixture())
        source = list(reveal_events(strokes, [0, 1, 2]))
        target = list(reveal_events(strokes, [2, 1, 0]))
        self.assertEqual([event[0] for event in source], [0, 0, 1, 2])
        self.assertEqual([event[0] for event in target], [2, 1, 0, 0])
        self.assertEqual([event[1] for event in target if event[0] == 0], [1, 2])
        self.assertEqual(
            len(source), sum(stroke_event_count(stroke) for stroke in strokes)
        )

    def test_stroke_aware_81_frame_schedule_preserves_the_complete_sketch(self) -> None:
        strokes = normalized_strokes(fixture())
        source_schedule, source_ranges, source_checkpoints = progressive_schedule(
            strokes, [0, 1, 2]
        )
        target_schedule, target_ranges, target_checkpoints = progressive_schedule(
            strokes, [2, 1, 0]
        )
        self.assertEqual(len(source_schedule), DRAWING_FRAMES)
        self.assertEqual(len(target_schedule), DRAWING_FRAMES)
        self.assertEqual(source_checkpoints[-1], 4)
        self.assertEqual(target_checkpoints[-1], 4)
        self.assertEqual(source_ranges[0]["source_stroke_index"], 0)
        self.assertEqual(target_ranges[0]["source_stroke_index"], 2)
        self.assertEqual(
            [event for frame in source_schedule for event in frame],
            list(reveal_events(strokes, [0, 1, 2])),
        )
        self.assertEqual(
            [event for frame in target_schedule for event in frame],
            list(reveal_events(strokes, [2, 1, 0])),
        )

    def test_extreme_point_imbalance_keeps_stroke_boundaries_visible(self) -> None:
        strokes = [
            [(index, 0) for index in range(76)],
            [(index, 1) for index in range(5966)],
        ]
        source_schedule, source_ranges, _ = progressive_schedule(strokes, [0, 1])
        target_schedule, target_ranges, _ = progressive_schedule(strokes, [1, 0])
        self.assertEqual(
            [(item["source_stroke_index"], item["start_frame"], item["end_frame"])
             for item in source_ranges],
            [(0, 6, 37), (1, 38, 68)],
        )
        self.assertEqual(
            [(item["source_stroke_index"], item["start_frame"], item["end_frame"])
             for item in target_ranges],
            [(1, 6, 37), (0, 38, 68)],
        )
        for schedule in (source_schedule, target_schedule):
            self.assertTrue(
                all(len({event[0] for event in frame_events}) <= 1 for frame_events in schedule)
            )
        self.assertEqual(
            [event for frame in source_schedule for event in frame],
            list(reveal_events(strokes, [0, 1])),
        )
        self.assertEqual(
            [event for frame in target_schedule for event in frame],
            list(reveal_events(strokes, [1, 0])),
        )

    def test_more_than_63_strokes_remains_one_complete_drawing(self) -> None:
        record = fixture()
        record["drawing"] = [
            [[index, index + 1], [index, index + 1], [1, 2]]
            for index in range(70)
        ]
        strokes = normalized_strokes(record)
        schedule, ranges, checkpoints = progressive_schedule(
            strokes, list(range(70))
        )
        self.assertEqual(len(strokes), 70)
        self.assertEqual(len(ranges), 70)
        self.assertEqual(len(schedule), DRAWING_FRAMES)
        self.assertEqual(checkpoints[-1], 70)

    def test_four_file_generation_and_exact_final_canvas(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            output = temporary / "output"
            record = fixture()
            locator = {
                "category": record["word"],
                "source_name": "full/raw/test category.ndjson",
                "source_version_id": "version-1",
                "source_sha256": "b" * 64,
                "source_line_number": 7,
                "key_id": record["key_id"],
            }
            pipeline = Task565Pipeline({}, output, commit=COMMIT)
            sample = pipeline.generate_one(42, locator, record)
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            validate_sample(sample, COMMIT)
            self.assertEqual(
                (sample / "prompt.txt").read_text(encoding="utf-8"), PROMPT + "\n"
            )
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            optional = metadata["optional"]
            self.assertEqual(optional["input_stroke_frame_ranges"][0]["source_stroke_index"], 0)
            self.assertEqual(optional["target_stroke_frame_ranges"][0]["source_stroke_index"], 2)
            input_frames = decoded_frames(sample / "input_video.mp4")
            target_frames = decoded_frames(sample / "target_video.mp4")
            self.assertEqual(len(input_frames), len(target_frames))
            self.assertEqual(
                len(input_frames),
                FRAMES_PER_SAMPLE,
            )
            self.assertEqual(optional["drawing_frame_count"], DRAWING_FRAMES)
            self.assertEqual(optional["normalization_scope"], "complete_source_drawing")
            self.assertLessEqual(
                float(
                    np.mean(
                        np.abs(input_frames[-1].astype(np.int16) - target_frames[-1].astype(np.int16))
                    )
                ),
                2.0,
            )


if __name__ == "__main__":
    unittest.main()
