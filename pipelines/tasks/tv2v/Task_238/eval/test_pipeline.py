"""Local deterministic tests for the Task_238 Draft."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline.config import (
    INPUT_KEYFRAME_STRIDE_FRAMES,
    PROMPT,
    START_CUE_MAX_FRAMES,
    START_CUE_MIN_FRAMES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import Task238Pipeline
from src.pipeline.render import (
    _input_frame_index,
    _input_keyframe_indices,
    _start_cue_frames,
)
from src.pipeline.selection import select_validation_records
from src.pipeline.source import category_url, derived_split, selection_score, validate_drawing

COMMIT = "a" * 40


def record(key_id: str, word: str, rank: int) -> dict:
    drawing = [
        [[10, 80, 140], [20, 120, 30], [0, 700, 1400]],
        [[40, 110, 180], [180, 70, 160], [1800, 2500, 3300]],
    ]
    return {
        "key_id": key_id,
        "word": word,
        "recognized": True,
        "drawing": drawing,
        "source_url": category_url(word),
        "selection_score_sha256": selection_score(word, key_id),
        "selection_rank_in_category": rank,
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


class Task238PipelineTest(unittest.TestCase):
    def test_rejects_backward_global_timestamp(self) -> None:
        invalid = record("1", "cat", 0)
        invalid["drawing"][1][2][0] = 100
        with self.assertRaisesRegex(ValueError, "globally nondecreasing"):
            validate_drawing(invalid)

    def test_input_anchor_density_bounds(self) -> None:
        for drawing_frames, expected_count in ((36, 7), (108, 19)):
            drawing_start_frame = _start_cue_frames(drawing_frames)
            anchors = _input_keyframe_indices(drawing_frames, drawing_start_frame)
            self.assertEqual(len(anchors), expected_count)
            self.assertEqual(anchors[0], drawing_start_frame)
            self.assertEqual(
                anchors[-1], drawing_start_frame + drawing_frames - 1
            )
            self.assertTrue(
                all(
                    end - start <= INPUT_KEYFRAME_STRIDE_FRAMES
                    for start, end in zip(anchors, anchors[1:])
                )
            )
            self.assertIsNone(
                _input_frame_index(
                    drawing_start_frame - 1, drawing_frames, drawing_start_frame
                )
            )
            for frame_index in range(
                drawing_start_frame, drawing_start_frame + drawing_frames
            ):
                anchor_index = _input_frame_index(
                    frame_index, drawing_frames, drawing_start_frame
                )
                self.assertIn(anchor_index, anchors)
                self.assertLessEqual(frame_index - anchor_index, 5)

    def test_four_file_generation_and_idempotent_skip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            temporary = Path(temporary_name)
            manifest = temporary / "selected.jsonl"
            records = [record("1001", "airplane", 0), record("1002", "cat", 0)]
            manifest.write_text(
                "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in records),
                encoding="utf-8",
            )
            output = temporary / "output"
            pipeline = Task238Pipeline(manifest, output, commit=COMMIT)
            self.assertEqual(
                pipeline.run(num_samples=2),
                {"processed": 2, "skipped": 0, "failed": 0},
            )
            self.assertEqual(
                pipeline.run(num_samples=2),
                {"processed": 0, "skipped": 2, "failed": 0},
            )
            repeat_output = temporary / "repeat-output"
            self.assertEqual(
                Task238Pipeline(manifest, repeat_output, commit=COMMIT).run(num_samples=2),
                {"processed": 2, "skipped": 0, "failed": 0},
            )
            for index in range(2):
                sample = output / f"{TASK_ID}_{TASK_NAME}_{index:09d}"
                repeat_sample = repeat_output / f"{TASK_ID}_{TASK_NAME}_{index:09d}"
                self.assertEqual(
                    {path.name for path in sample.iterdir()},
                    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
                )
                for role in ("input", "target"):
                    video = sample / f"{role}_video.mp4"
                    reader = imageio_ffmpeg.read_frames(str(video))
                    try:
                        encoding = next(reader)
                    finally:
                        reader.close()
                    self.assertEqual(encoding["codec"], "h264")
                    self.assertTrue(encoding["pix_fmt"].startswith("yuv420p"))
                    payload = video.read_bytes()
                    self.assertLess(payload.find(b"moov"), payload.find(b"mdat"))
                    self.assertEqual(payload, (repeat_sample / video.name).read_bytes())
                metadata = json.loads(
                    (sample / "metadata.json").read_text(encoding="utf-8")
                )
                optional = metadata["optional"]
                self.assertEqual(
                    optional["input_temporal_mode"],
                    "start_cued_six_frame_stride_step_hold",
                )
                self.assertEqual(
                    optional["target_temporal_mode"],
                    "continuous_interpolation_after_start_cue",
                )
                self.assertEqual(
                    optional["input_keyframe_stride_frames"],
                    INPUT_KEYFRAME_STRIDE_FRAMES,
                )
                self.assertEqual(
                    optional["input_keyframe_count"],
                    len(optional["input_keyframe_indices"]),
                )
                self.assertEqual(
                    (sample / "prompt.txt").read_text(encoding="utf-8"),
                    PROMPT + "\n",
                )
                input_frames = decoded_frames(sample / "input_video.mp4")
                target_frames = decoded_frames(sample / "target_video.mp4")
                self.assertEqual(len(input_frames), len(target_frames))
                drawing_frames = optional["drawing_frame_count"]
                drawing_start_frame = optional["drawing_start_frame"]
                self.assertEqual(
                    drawing_start_frame, _start_cue_frames(drawing_frames)
                )
                self.assertEqual(
                    optional["input_start_cue_frames"], drawing_start_frame
                )
                self.assertGreaterEqual(drawing_start_frame, START_CUE_MIN_FRAMES)
                self.assertLessEqual(drawing_start_frame, START_CUE_MAX_FRAMES)
                expected_keyframes = _input_keyframe_indices(
                    drawing_frames, drawing_start_frame
                )
                self.assertEqual(optional["input_keyframe_indices"], expected_keyframes)
                self.assertGreaterEqual(optional["input_keyframe_count"], 7)
                self.assertTrue(
                    all(
                        end - start <= INPUT_KEYFRAME_STRIDE_FRAMES
                        for start, end in zip(
                            expected_keyframes, expected_keyframes[1:]
                        )
                    ),
                    "input partial-drawing states must never be held over six frames",
                )
                self.assertEqual(
                    optional["input_keyframe_indices"][-1],
                    drawing_start_frame + drawing_frames - 1,
                )
                for frame_index in range(drawing_start_frame):
                    self.assertGreater(
                        float(
                            np.mean(
                                np.abs(
                                    input_frames[frame_index].astype(np.int16)
                                    - target_frames[frame_index].astype(np.int16)
                                )
                            )
                        ),
                        0.05,
                        "input must show a visible start-point cue over blank target",
                    )
                for frame_index in range(drawing_start_frame, len(input_frames)):
                    input_frame = input_frames[frame_index]
                    anchor_index = _input_frame_index(
                        frame_index, drawing_frames, drawing_start_frame
                    )
                    self.assertIsNotNone(anchor_index)
                    difference = float(
                        np.mean(
                            np.abs(
                                input_frame.astype(np.int16)
                                - target_frames[anchor_index].astype(np.int16)
                            )
                        )
                    )
                    self.assertLessEqual(difference, 2.0)
                self.assertTrue(
                    any(
                        float(
                            np.mean(
                                np.abs(
                                    input_frame.astype(np.int16)
                                    - target_frame.astype(np.int16)
                                )
                            )
                        )
                        > 0.5
                        for input_frame, target_frame in zip(
                            input_frames[drawing_start_frame:],
                            target_frames[drawing_start_frame:],
                        )
                    ),
                    "input must omit visible in-between drawing states",
                )
                validate_sample(sample, expected_commit=COMMIT)
            selection = temporary / "selection.json"
            selection.write_text(
                json.dumps(
                    {
                        "schema_version": "task238-validation-selection/1",
                        "task": {
                            "id": "Task_238",
                            "name": "doodle_stroke_order_reconstruction",
                        },
                        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                        "sample_count": 2,
                        "source_ids": [records[1]["key_id"], records[0]["key_id"]],
                    }
                ),
                encoding="utf-8",
            )
            audit = temporary / "audit.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "audit_samples.py"),
                    "--manifest",
                    str(manifest),
                    "--sample-root",
                    str(output),
                    "--selection",
                    str(selection),
                    "--expected-commit",
                    COMMIT,
                    "--output",
                    str(audit),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(audit.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(
                [result["source_id"] for result in report["results"]],
                [records[1]["key_id"], records[0]["key_id"]],
            )

    def test_risk_selection_is_unique_and_deterministic(self) -> None:
        records = []
        categories = [
            "airplane",
            "bicycle",
            "cat",
            "chair",
            "clock",
            "dog",
            "face",
            "fish",
            "flower",
            "house",
            "tree",
            "umbrella",
        ]
        for index, category in enumerate(categories):
            item = record(str(10000 + index), category, 0)
            item["drawing"][-1][2][-1] += index * 100
            item["drawing"].extend(item["drawing"][: index % 4])
            records.append(item)
        for desired_split in ("validation", "test"):
            candidate_id = 20000
            while derived_split(str(candidate_id)) != desired_split:
                candidate_id += 1
            item = record(str(candidate_id), categories[len(records) % len(categories)], 0)
            records.append(item)
        selected = select_validation_records(records)
        self.assertEqual(selected, select_validation_records(records))
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({item["ordinal"] for item in selected}), 8)
        self.assertEqual(
            {item["stratum"] for item in selected},
            {
                "fewest_strokes",
                "most_strokes",
                "fewest_points",
                "most_points",
                "shortest_duration",
                "longest_duration",
                "validation_split",
                "test_split",
            },
        )


if __name__ == "__main__":
    unittest.main()
