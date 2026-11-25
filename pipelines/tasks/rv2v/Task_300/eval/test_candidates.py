"""Focused deterministic candidate-contract tests for Task 300."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cache_dense_annotations import obtain as obtain_dense
from PIL import Image, ImageChops

from pipeline.candidates import (
    Candidate,
    SourceAsset,
    _assess_group,
    build_candidate_manifest,
)
from pipeline.config import (
    build_prompt,
    nominal_fps,
    ordered_entity_names,
)
from pipeline.pipeline import Task300Pipeline
from pipeline.render import (
    build_entity_palette,
    class_color,
    render_frame,
)


def frame(number: int, *, segments: list | None = None) -> dict:
    annotation = {
        "id": f"entity-{number}",
        "name": "cup",
        "class_id": 1,
        "type": 1,
        "segments": segments or [[[0, 0], [2, 0], [1, 2]]],
    }
    return {
        "image": {
            "video": "P01_01",
            "interpolation": "P01_01_0000",
            "name": f"P01_01_frame_{number:010d}.png",
        },
        "annotations": [annotation],
    }


class CandidateTests(unittest.TestCase):
    def test_valid_contiguous_interval(self) -> None:
        candidate, reasons = _assess_group(
            [frame(1), frame(2)], "train", "P01_01"
        )
        self.assertEqual(reasons, [])
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate["frame_count"], 2)
        self.assertEqual(candidate["candidate_id"], "train/P01_01/P01_01_0000/1-2")

    def test_non_contiguous_interval_is_rejected(self) -> None:
        candidate, reasons = _assess_group(
            [frame(1), frame(3)], "train", "P01_01"
        )
        self.assertIsNone(candidate)
        self.assertEqual(reasons, ["dense_frame_sequence_not_contiguous"])

    def test_cross_subsequence_interval_is_retained_and_flagged(self) -> None:
        candidate, reasons = _assess_group(
            [frame(1), frame(2)],
            "train",
            "P01_01",
            {1: "P01_01_seq_00001", 2: "P01_01_seq_00002"},
        )
        self.assertEqual(reasons, [])
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertTrue(candidate["crosses_subsequence_boundary"])

    def test_generation_revalidates_cross_subsequence_flag(self) -> None:
        frames = [frame(1), frame(2)]
        anchors = {1: "P01_01_seq_00001", 2: "P01_01_seq_00002"}
        observed, reasons = _assess_group(
            frames, "train", "P01_01", anchors
        )
        self.assertEqual(reasons, [])
        assert observed is not None
        candidate = Candidate(index=0, **observed)
        sparse = {
            "video_annotations": [
                {
                    "image": {
                        "name": f"P01_01_frame_{number:010d}.png",
                        "subsequence": subsequence,
                    }
                }
                for number, subsequence in anchors.items()
            ]
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "P01_01.json"
            path.write_text(json.dumps(sparse), encoding="utf-8")
            Task300Pipeline._validate_candidate(candidate, frames, path)

    def test_degenerate_fragments_are_ignored_when_a_polygon_remains(self) -> None:
        candidate, reasons = _assess_group(
            [frame(1, segments=[[[0, 0]], [[0, 0], [2, 0], [1, 2]]])],
            "train",
            "P01_01",
        )
        self.assertEqual(reasons, [])
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertTrue(candidate["has_degenerate_segment"])
        self.assertEqual(candidate["max_components_per_annotation"], 1)

    def test_annotation_without_a_polygon_is_rejected(self) -> None:
        candidate, reasons = _assess_group(
            [frame(1, segments=[[[0, 0]], [[0, 0], [1, 1]]])],
            "train",
            "P01_01",
        )
        self.assertIsNone(candidate)
        self.assertEqual(reasons, ["empty_annotation_geometry"])

    def test_nominal_fps(self) -> None:
        self.assertEqual(nominal_fps("P01_01"), 60)
        self.assertEqual(nominal_fps("P01_101"), 50)
        with self.assertRaises(ValueError):
            nominal_fps("bad")

    def test_prompt_delegates_exact_object_rgb_and_label_to_reference(self) -> None:
        observed = ordered_entity_names(
            ["pan", "right hand", "meat packaging", "left hand", "pan"]
        )
        self.assertEqual(
            observed,
            ["left hand", "right hand", "meat packaging", "pan"],
        )
        prompt = build_prompt()
        self.assertEqual(
            prompt,
            "Using reference/entity_palette.json, add a semi-transparent mask and a "
            "readable label to every referenced tracked object wherever it appears in "
            "this clip. Apply each object's exact RGB value to its mask and use its label "
            "as the visible text. Use leader lines when needed to connect labels to masks. "
            "Preserve the original timing, geometry, camera motion, and all unreferenced "
            "pixels.",
        )
        self.assertNotIn("VISOR", prompt)

    def test_reference_maps_each_object_to_exact_label_and_rgb(self) -> None:
        palette = build_entity_palette(
            [
                {"class_id": 301, "name": "right hand"},
                {"class_id": 7, "name": "pan"},
                {"class_id": 302, "name": "right hand"},
                {"class_id": 301, "name": "right hand"},
            ]
        )
        self.assertEqual(palette["schema_version"], "task300-entity-palette/1")
        self.assertEqual(palette["mask_alpha"], {"numerator": 115, "denominator": 255})
        self.assertEqual(
            palette["objects"],
            [
                {
                    "object_id": 301,
                    "label": "right hand",
                    "rgb": list(class_color(301)),
                },
                {
                    "object_id": 302,
                    "label": "right hand",
                    "rgb": list(class_color(302)),
                },
                {"object_id": 7, "label": "pan", "rgb": list(class_color(7))},
            ],
        )

    def test_reference_rejects_conflicting_object_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            build_entity_palette(
                [
                    {"class_id": 5, "name": "pan"},
                    {"class_id": 5, "name": "plate"},
                ]
            )

    def test_candidate_census_concurrency_is_bounded(self) -> None:
        with self.assertRaisesRegex(ValueError, "concurrency must be in"):
            build_candidate_manifest(
                Path("missing"), Path("missing"), Path("missing"), concurrency=0
            )

    def test_mask_and_labels_change_only_declared_support(self) -> None:
        source = Image.new("RGB", (854, 480), (32, 64, 96))
        annotations = [
            {
                "id": "one",
                "name": "cup",
                "class_id": 1,
                "type": 1,
                "segments": [[[20, 20], [80, 20], [80, 80], [20, 80]]],
            },
            {
                "id": "two",
                "name": "right hand",
                "class_id": 301,
                "type": 0,
                "segments": [[[60, 60], [140, 60], [140, 120], [60, 120]]],
            },
        ]
        rendered = render_frame(source, annotations)
        self.assertEqual(len(rendered.labels), 2)
        self.assertNotEqual(rendered.labels[0].box, rendered.labels[1].box)
        self.assertGreater(rendered.mask_pixel_count, 0)
        self.assertGreater(rendered.max_annotation_mask_pixels, 0)
        self.assertLessEqual(
            rendered.min_annotation_mask_pixels,
            rendered.max_annotation_mask_pixels,
        )
        difference = ImageChops.difference(source, rendered.image).convert("L")
        outside = ImageChops.multiply(
            difference,
            rendered.changed_support.point(lambda value: 0 if value else 255),
        )
        self.assertIsNone(outside.getbbox())

    def test_class_colour_is_stable_and_bright(self) -> None:
        self.assertEqual(class_color(301), class_color(301))
        self.assertNotEqual(class_color(301), class_color(300))
        self.assertGreater(max(class_color(301)), 200)

    def test_dense_cache_accepts_only_exact_existing_payload(self) -> None:
        payload = b"exact dense archive fixture"
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            destination = cache / "P01_01_interpolations.zip"
            destination.write_bytes(payload)
            asset = SourceAsset(
                uri="s3://__OMNI_TV2V_BUCKET__/example.zip",
                bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                etag="fixture",
                version_id="fixture-version",
            )
            result = obtain_dense("P01_01", asset, cache, None, 1)
        self.assertEqual(
            result,
            {"video_id": "P01_01", "status": "cached", "bytes": len(payload)},
        )


if __name__ == "__main__":
    unittest.main()
