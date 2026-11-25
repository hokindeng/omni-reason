"""Synthetic Task_146 pipeline and timeline tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline.mapping import (
    action_color_mapping,
    action_color_rgb,
    mapped_prompt,
    validate_mapped_prompt,
)
from src.pipeline.pipeline import (
    Task146Pipeline,
    validate_decoded_interval_bounds,
    validate_frame_count_alignment,
)
from src.pipeline.render import allocate_rows


class TimelineTest(unittest.TestCase):
    def test_overlaps_use_separate_rows_and_touching_intervals_overlap(self) -> None:
        segments, rows = allocate_rows(
            [
                {"id": 1, "label_id": 1, "label": "b", "frame_ids": [2, 5]},
                {"id": 0, "label_id": 0, "label": "a", "frame_ids": [0, 2]},
                {"id": 2, "label_id": 2, "label": "c", "frame_ids": [6, 7]},
            ]
        )
        self.assertEqual(rows, 2)
        self.assertEqual([item["_row"] for item in segments], [0, 1, 0])

    def test_prompt_and_renderer_share_unique_official_label_colors(self) -> None:
        segments = [
            {"id": 0, "label_id": 14, "label": "Hitting something", "frame_ids": [1, 4]},
            {"id": 1, "label_id": 45, "label": "Putting something", "frame_ids": [4, 8]},
            {"id": 2, "label_id": 14, "label": "Hitting something", "frame_ids": [9, 10]},
        ]
        mapping = action_color_mapping(segments)
        self.assertEqual([item["label_id"] for item in mapping], [14, 45])
        self.assertEqual(len({tuple(item["active_color_rgb"]) for item in mapping}), 2)
        prompt = mapped_prompt(mapping)
        self.assertIn('- "Hitting something" -> RGB(', prompt)
        self.assertNotIn("label_id", prompt)
        self.assertIn("draw no words in the target video", prompt)
        validate_mapped_prompt(prompt, mapping)
        with self.assertRaises(ValueError):
            validate_mapped_prompt(prompt.replace("RGB(", "RGB(0, 0, 0); ", 1), mapping)

    def test_all_official_train_label_ids_have_unique_colors(self) -> None:
        colors = [action_color_rgb(label_id) for label_id in range(63)]
        self.assertEqual(len(colors), len(set(colors)))


class PipelineTest(unittest.TestCase):
    def test_media_tail_padding_is_allowed_but_missing_media_frames_fail(self) -> None:
        validate_frame_count_alignment(annotation_total=846, decoded_total=850)
        validate_frame_count_alignment(annotation_total=851, decoded_total=850)
        with self.assertRaisesRegex(ValueError, "frame-count mismatch"):
            validate_frame_count_alignment(annotation_total=852, decoded_total=850)

    def test_interval_must_end_before_decoded_frame_count(self) -> None:
        validate_decoded_interval_bounds([{"frame_ids": [1, 9]}], decoded_total=10)
        with self.assertRaisesRegex(ValueError, "official action interval"):
            validate_decoded_interval_bounds([{"frame_ids": [1, 10]}], decoded_total=10)

    def test_four_file_output_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task146-test-") as temporary_name:
            root = Path(temporary_name)
            source = root / "source.mp4"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
            )
            for index in range(10):
                writer.write(np.full((120, 160, 3), index * 10, dtype=np.uint8))
            writer.release()
            videos = root / "videos.zip"
            with zipfile.ZipFile(videos, "w") as archive:
                archive.write(source, "videos/video_1.mp4")
            record = {
                "metadata": {"num_frames": 10},
                "action_localisation": [
                    {"id": 0, "label_id": 4, "label": "Open", "frame_ids": [1, 4]},
                    {"id": 1, "label_id": 5, "label": "Close", "frame_ids": [4, 8]},
                ],
            }
            annotations = root / "annotations.zip"
            with zipfile.ZipFile(annotations, "w") as archive:
                archive.writestr("actions.json", json.dumps({"video_1": record}))
            ids = ["video_1"] + [f"video_{index}" for index in range(2, 1001)]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"selected_count": 1000, "selected_video_ids": ids}))
            output = root / "output"
            commit = "a" * 40
            pipeline = Task146Pipeline(
                manifest, annotations, videos, output, commit=commit
            )
            self.assertEqual(
                pipeline.run(num_samples=1), {"processed": 1, "skipped": 0, "failed": 0}
            )
            sample = output / "Task_146_video_action_boundary_visualization_000000000"
            validate_sample(sample, commit)
            metadata = json.loads((sample / "metadata.json").read_text())
            self.assertEqual(metadata["schema_version"], "1.2")
            self.assertEqual(metadata["pipeline"]["commit"], commit)
            mapping = metadata["optional"]["action_color_mapping"]
            self.assertEqual([item["label_id"] for item in mapping], [4, 5])
            prompt = (sample / "prompt.txt").read_text().rstrip("\n")
            self.assertEqual(prompt, mapped_prompt(mapping))
            self.assertIn("draw no words in the target video", prompt)
            self.assertNotIn("label_id", prompt)
            self.assertEqual(
                pipeline.run(num_samples=1), {"processed": 0, "skipped": 1, "failed": 0}
            )


if __name__ == "__main__":
    unittest.main()
