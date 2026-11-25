from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sketchgraphs.data import EntityType
from sketchgraphs.data.sequence import NodeOp


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import EXPECTED_SAMPLES, SOURCE_OBJECTS  # noqa: E402
from src.pipeline.pipeline import candidate_for_index  # noqa: E402
from src.pipeline.render import bounds_for, extract_primitives, render_frame  # noqa: E402


class Task619Tests(unittest.TestCase):
    def test_candidate_boundaries(self):
        self.assertEqual(candidate_for_index(0).split, "train")
        validation = int(SOURCE_OBJECTS["train"]["count"])
        test = validation + int(SOURCE_OBJECTS["validation"]["count"])
        self.assertEqual(candidate_for_index(validation).split, "validation")
        self.assertEqual(candidate_for_index(validation).local_index, 0)
        self.assertEqual(candidate_for_index(test).split, "test")
        self.assertEqual(candidate_for_index(EXPECTED_SAMPLES - 1).split, "test")
        with self.assertRaises(ValueError):
            candidate_for_index(EXPECTED_SAMPLES)

    def test_semantic_color_preserves_ink_support(self):
        sequence = [
            NodeOp(EntityType.External),
            NodeOp(EntityType.Point, {"isConstruction": False, "x": 0.0, "y": 0.0}),
            NodeOp(
                EntityType.Line,
                {
                    "isConstruction": False,
                    "dirX": 1.0,
                    "dirY": 0.0,
                    "pntX": 0.0,
                    "pntY": 0.25,
                    "startParam": -0.5,
                    "endParam": 0.5,
                },
            ),
            NodeOp(
                EntityType.Circle,
                {
                    "isConstruction": True,
                    "clockwise": False,
                    "xCenter": 0.0,
                    "yCenter": 0.0,
                    "xDir": 1.0,
                    "yDir": 0.0,
                    "radius": 0.4,
                },
            ),
        ]
        primitives = extract_primitives(sequence)
        bounds = bounds_for(primitives)
        monochrome = render_frame(primitives, len(primitives), semantic_color=False, bounds=bounds)
        semantic = render_frame(primitives, len(primitives), semantic_color=True, bounds=bounds)
        mono_ink = np.any(monochrome < 250, axis=2)
        semantic_ink = np.any(semantic < 250, axis=2)
        intersection = np.logical_and(mono_ink, semantic_ink).sum()
        union = np.logical_or(mono_ink, semantic_ink).sum()
        self.assertGreater(intersection / union, 0.98)
        self.assertFalse(np.array_equal(monochrome, semantic))

    def test_blank_frame_is_white(self):
        primitives = extract_primitives(
            [NodeOp(EntityType.Point, {"isConstruction": False, "x": 0.0, "y": 0.0})]
        )
        frame = render_frame(primitives, 0, semantic_color=True)
        self.assertTrue(np.all(frame == 255))


if __name__ == "__main__":
    unittest.main()
