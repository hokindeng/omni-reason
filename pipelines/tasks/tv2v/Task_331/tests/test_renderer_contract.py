from __future__ import annotations

import ast
import hashlib
import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).parents[1]
RENDERER = TASK_ROOT / "scripts" / "render_pair_preflight.py"
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    APP_RENDERER,
    PIPELINE_VERSION,
    RENDERER_MODE,
    RENDERER_SHA256,
    SCENE_PALETTE,
    SEGMENTATION_ANNOTATOR,
    SEGMENTATION_COLORIZE,
    SEMANTIC_LABEL_TYPE,
)


def literal_assignments() -> dict[str, object]:
    tree = ast.parse(RENDERER.read_text(encoding="utf-8"))
    values: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name):
            try:
                values[target.id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return values


class RendererContractTest(unittest.TestCase):
    def test_renderer_embeds_the_frozen_visual_contract(self) -> None:
        values = literal_assignments()
        self.assertEqual(values["ROLE_COLORS_HEX"]["neutral"], "#F2F2F2")
        self.assertEqual(values["ROLE_COLORS_HEX"]["tool"], "#E69F00")
        self.assertEqual(values["ROLE_COLORS_HEX"]["target"], "#56B4E9")
        self.assertEqual(values["CAMERA_DISTANCE_FACTOR"], 1.40)
        self.assertEqual(values["CAMERA_PADDING_M"], 0.18)
        self.assertEqual(values["MIN_ROLE_PIXELS"], 500)
        self.assertEqual(values["MIN_VISIBLE_FRAME_FRACTION"], 0.80)
        self.assertEqual(values["SCENE_COLORS_HEX"], SCENE_PALETTE)

    def test_integer_semantic_buffer_is_the_frozen_render_basis(self) -> None:
        self.assertEqual(PIPELINE_VERSION, "0.2.3")
        self.assertEqual(APP_RENDERER, "RaytracedLighting")
        self.assertEqual(RENDERER_MODE, "semantic_segmentation")
        self.assertEqual(SEGMENTATION_ANNOTATOR, "semantic_segmentation")
        self.assertFalse(SEGMENTATION_COLORIZE)
        self.assertEqual(SEMANTIC_LABEL_TYPE, "class")

    def test_renderer_script_matches_frozen_digest(self) -> None:
        self.assertEqual(
            hashlib.sha256(RENDERER.read_bytes()).hexdigest(), RENDERER_SHA256
        )


if __name__ == "__main__":
    unittest.main()
