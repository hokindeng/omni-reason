from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import Candidate, ExpressionRecord, TaskPipeline  # noqa: E402
from src.pipeline.config import PIPELINE_VERSION, PRESENTATION_FPS  # noqa: E402
from src.pipeline.rle import decode_rle, normalized_rle  # noqa: E402
from src.pipeline.source import expression_problem  # noqa: E402


class Task156FastTests(unittest.TestCase):
    def test_presentation_cadence_is_frozen_at_ten_fps(self) -> None:
        self.assertEqual(PRESENTATION_FPS, 10.0)
        self.assertEqual(PIPELINE_VERSION, "0.2.0")

    def test_frozen_prompt_is_exact_and_has_no_trailing_newline(self) -> None:
        expression = "bird moving left"
        expected = (
            'Segment the object or objects described as "bird moving left" throughout '
            "the video. In every frame, overlay a semi-transparent red mask that "
            "exactly covers the described object(s) wherever they are visible. Do not "
            "cover any other object, and keep everything else in the video unchanged."
        )
        observed = TaskPipeline.prompt(expression)
        self.assertEqual(observed, expected)
        self.assertFalse(observed.endswith("\n"))

    def test_expression_validation_rejects_empty_and_corrupt_text(self) -> None:
        self.assertEqual(expression_problem(" \t\n ")[0], "empty-expression")
        self.assertEqual(expression_problem("bad\ufffdtext")[0], "garbled-expression")
        self.assertEqual(expression_problem("bad\ud800text")[0], "garbled-expression")
        self.assertEqual(expression_problem("bad\x00text")[0], "garbled-expression")
        self.assertIsNone(expression_problem(" valid motion expression "))

    def test_uncompressed_rle_uses_coco_column_major_order(self) -> None:
        image = decode_rle({"size": [2, 3], "counts": [1, 2, 1, 2]})
        self.assertEqual(image.size, (3, 2))
        self.assertEqual(
            list(image.get_flattened_data()),
            [0, 255, 255, 255, 0, 255],
        )

    def test_compressed_rle_matches_the_same_official_mask(self) -> None:
        compressed = decode_rle({"size": [2, 3], "counts": "1210"})
        uncompressed = decode_rle({"size": [2, 3], "counts": [1, 2, 1, 2]})
        self.assertEqual(compressed.tobytes(), uncompressed.tobytes())

    def test_rle_rejects_wrong_geometry_and_extra_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "do not equal mask geometry"):
            normalized_rle({"size": [2, 3], "counts": [1, 2]})
        with self.assertRaisesRegex(ValueError, "exactly size and counts"):
            normalized_rle({"size": [2, 3], "counts": [1, 2, 1, 2], "extra": True})

    def test_overlay_is_round_half_up_and_background_is_unchanged(self) -> None:
        source = Image.new("RGB", (2, 1))
        source.putdata([(0, 1, 254), (20, 40, 60)])
        mask = Image.frombytes("L", (2, 1), bytes([255, 0]))
        target = TaskPipeline._overlay(source, mask)
        self.assertEqual(
            list(target.get_flattened_data()), [(128, 1, 127), (20, 40, 60)]
        )

    def test_explicit_indices_preserve_canonical_candidate_ids(self) -> None:
        record = ExpressionRecord(
            split="train",
            video_id="video",
            expression_id="0",
            expression="object moving",
            object_ids=("1",),
            annotation_ids=("10",),
            frame_names=("00000",),
            instance_visible_frame_counts=(1,),
            frames_with_any_target=1,
            width=2,
            height=2,
        )
        candidates = (
            Candidate(
                0, "Task_156_motion_expression_referring_segmentation_000000000", record
            ),
            Candidate(
                1, "Task_156_motion_expression_referring_segmentation_000000001", record
            ),
        )
        selected = TaskPipeline.select(
            candidates,
            num_samples=None,
            sample_indices=(1,),
        )
        self.assertEqual(selected, (candidates[1],))
        with self.assertRaisesRegex(ValueError, "Unknown sample indices"):
            TaskPipeline.select(candidates, num_samples=None, sample_indices=(2,))


if __name__ == "__main__":
    unittest.main()
