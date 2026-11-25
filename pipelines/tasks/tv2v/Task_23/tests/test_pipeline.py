from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    Candidate,
    _read_manifest,
    build_prompt,
    validate_non_overlapping,
    validate_version_binding,
)


def candidate(start: float, duration: float, *, uri: str = "s3://bucket/source.mp4") -> Candidate:
    return Candidate(uri, None, uri, None, "test", "train", "source", start, start, duration,
                     {"name": "custom", "width_ratio": 0.7, "height_ratio": 0.8,
                      "x_anchor": 0.25, "y_anchor": 0.75})


class WindowTests(unittest.TestCase):
    def test_prompt_states_input_and_output_pixel_dimensions(self) -> None:
        prompt = build_prompt(
            {"x": 76, "y": 44, "width": 358, "height": 200},
            {"width": 512, "height": 288},
        )
        self.assertIn(
            "The input video is 512x288 pixels and masked into a visible region of "
            "358x200 pixels.",
            prompt,
        )
        self.assertIn(
            "The output video is cropped from its original resolution to 512x288 pixels.",
            prompt,
        )

    def test_touching_half_open_windows_are_valid(self) -> None:
        validate_non_overlapping([candidate(0, 2), candidate(2, 2)])

    def test_overlapping_windows_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate_non_overlapping([candidate(0, 2), candidate(1.999, 2)])

    def test_different_sources_are_independent(self) -> None:
        validate_non_overlapping([candidate(0, 2, uri="s3://bucket/a.mp4"),
                                  candidate(0, 2, uri="s3://bucket/b.mp4")])

    def test_manifest_order_and_custom_crop_are_preserved(self) -> None:
        payload = {"candidates": [
            {"media_uri": "s3://bucket/b.mp4", "source_uri": "s3://raw/archive#b.mp4",
             "dataset": "B", "split": "validation", "source_id": "b",
             "window": {"start_seconds": 2, "duration_seconds": 2},
             "crop": {"name": "right", "width_ratio": 0.61, "height_ratio": 1,
                      "x_anchor": 1, "y_anchor": 0.5}},
            {"media_uri": "s3://bucket/a.mp4", "dataset": "A", "source_id": "a",
             "window": {"start_seconds": 0, "duration_seconds": 2},
             "crop": {"name": "top", "width_ratio": 1, "height_ratio": 0.66,
                      "x_anchor": 0.5, "y_anchor": 0}},
        ]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = _read_manifest(path)
        self.assertEqual([item.source_id for item in result], ["b", "a"])
        self.assertEqual(result[0].crop["width_ratio"], 0.61)
        self.assertEqual(result[0].source_uri, "s3://raw/archive#b.mp4")

    def test_source_timeline_can_differ_from_extraction_timeline(self) -> None:
        payload = {"candidates": [{
            "media_uri": "s3://derived/clip.mp4", "source_uri": "s3://raw/archive#clip.mp4",
            "dataset": "derived", "source_id": "clip",
            "window": {"start_seconds": 0, "source_start_seconds": 12.5,
                       "duration_seconds": 2},
            "crop": {"name": "center", "width_ratio": 0.8, "height_ratio": 0.8,
                     "x_anchor": 0.5, "y_anchor": 0.5},
        }]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = _read_manifest(path)
        self.assertEqual(result[0].media_start_seconds, 0)
        self.assertEqual(result[0].source_start_seconds, 12.5)

    def test_formal_s3_candidate_requires_both_version_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "media_version_id"):
            validate_version_binding(candidate(0, 2))
        bound = Candidate(
            "s3://bucket/media.mp4", "media-version", "s3://bucket/archive.zip#clip.mp4",
            "source-version", "test", "train", "source", 0, 0, 2,
            {"name": "custom", "width_ratio": 0.7, "height_ratio": 0.8,
             "x_anchor": 0.25, "y_anchor": 0.75},
        )
        validate_version_binding(bound)


if __name__ == "__main__":
    unittest.main()
