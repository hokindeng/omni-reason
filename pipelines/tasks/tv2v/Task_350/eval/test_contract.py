from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from core.base import canonical_json
from src.pipeline.config import CLASS_COLORS, CLASS_NAMES, OUTPUT_HEIGHT, OUTPUT_WIDTH
from src.pipeline.geometry import project_world_points
from src.pipeline.prompt import PROMPT
from src.pipeline.render import build_support, render_overlay
from src.pipeline.source import load_manifest


class ContractTests(unittest.TestCase):
    def test_prompt_is_specific_and_dataset_agnostic(self) -> None:
        self.assertNotIn("pandaset", PROMPT.lower())
        for instruction in (
            "pylons in yellow",
            "road barriers in red",
            "cones in pink",
            "construction signs in cyan",
            "temporary construction barriers in purple",
            "translucent mask",
            "readable class name",
        ):
            self.assertIn(instruction, PROMPT.lower())
        self.assertEqual(CLASS_COLORS[37], (255, 130, 190))

    def test_ontology_excludes_ordinary_signs(self) -> None:
        self.assertEqual(set(CLASS_NAMES), {34, 35, 37, 38, 39})
        self.assertNotIn(36, CLASS_NAMES)

    def test_projection_is_bounded(self) -> None:
        pose = {
            "heading": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        }
        pixels, depth, valid = project_world_points(
            np.asarray([[0.0, 0.0, 10.0], [100.0, 0.0, 1.0], [0.0, 0.0, -1.0]]),
            pose,
            {"fx": 100.0, "fy": 100.0, "cx": 320.0, "cy": 180.0},
            source_width=640,
            source_height=360,
            output_width=OUTPUT_WIDTH,
            output_height=OUTPUT_HEIGHT,
        )
        self.assertEqual(pixels.tolist(), [[320, 180]])
        self.assertEqual(depth.tolist(), [10.0])
        self.assertEqual(valid.tolist(), [True, False, False])

    def test_overlay_changes_only_when_target_support_exists(self) -> None:
        pose = {
            "heading": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        }
        support = build_support(
            np.asarray([[0.0, 0.0, 10.0]]),
            np.asarray([34]),
            pose,
            {"fx": 100.0, "fy": 100.0, "cx": 320.0, "cy": 180.0},
            source_width=640,
            source_height=360,
        )
        source = Image.new("RGB", (640, 360), (80, 80, 80))
        target = render_overlay(source, support)
        self.assertGreater(support.total_pixels, 0)
        self.assertFalse(np.array_equal(np.asarray(source), np.asarray(target)))

    def test_manifest_hash_is_fail_closed(self) -> None:
        payload = {
            "schema": "task350-pandaset-candidate-manifest/1",
            "source_archive_sha256": "6e2f978fe8e98a8708ca00acae86415096868eccc2effe9826db57514582433e",
            "candidates": [],
        }
        import hashlib

        payload["manifest_sha256"] = hashlib.sha256(
            canonical_json(payload).encode()
        ).hexdigest()
        payload["candidates"] = [{"canonical_index": 1}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path, Path(temporary))


if __name__ == "__main__":
    unittest.main()
