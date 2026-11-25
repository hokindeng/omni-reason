from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Rendering tests do not open HDF5 data. Keep them runnable in lightweight
# review environments that have NumPy/Pillow but not the formal h5py runtime.
try:
    import h5py  # noqa: F401
except ModuleNotFoundError:
    sys.modules["h5py"] = types.ModuleType("h5py")

from src.pipeline.config import PROMPT
from src.pipeline.physics import FrameState
from src.pipeline.render import (
    BLACK,
    CYAN,
    MAGENTA,
    OBJECT_A_LABEL,
    OBJECT_B_LABEL,
    _mask_anchor,
    _object_label,
    render_input,
)


class ObjectIdentityTest(unittest.TestCase):
    def test_prompt_explains_both_visual_identities(self) -> None:
        self.assertIn("magenta outline", PROMPT)
        self.assertIn(f"'{OBJECT_A_LABEL}' label", PROMPT)
        self.assertIn("cyan outline", PROMPT)
        self.assertIn(f"'{OBJECT_B_LABEL}' label", PROMPT)
        self.assertIn("object B with respect to object A", PROMPT)

    def test_mask_anchor_is_a_visible_object_pixel(self) -> None:
        mask = np.zeros((48, 48), dtype=bool)
        mask[4:12, 4:10] = True
        mask[28:44, 30:45] = True
        x, y = _mask_anchor(mask).astype(int)
        self.assertTrue(mask[y, x])

    def test_rendered_markers_are_directly_anchored_to_both_masks(self) -> None:
        rgb = np.full((128, 128, 3), 96, dtype=np.uint8)
        mask_a = np.zeros((128, 128), dtype=bool)
        mask_b = np.zeros((128, 128), dtype=bool)
        mask_a[44:76, 18:42] = True
        mask_b[30:62, 88:116] = True
        state = FrameState(
            rgb=rgb,
            id_image=rgb.copy(),
            mask_a=mask_a,
            mask_b=mask_b,
            position_a=np.zeros(3),
            position_b=np.ones(3),
            velocity_a=np.zeros(3),
            velocity_b=np.ones(3),
            projection=np.eye(4),
            camera=np.eye(4),
        )
        rendered = np.asarray(render_input(state))
        for mask, color in ((mask_a, MAGENTA), (mask_b, CYAN)):
            x, y = _mask_anchor(mask).astype(int)
            neighborhood = rendered[y - 7:y + 8, x - 7:x + 8]
            self.assertTrue(np.any(np.all(neighborhood == color, axis=2)))
            self.assertTrue(np.any(np.all(neighborhood == BLACK, axis=2)))

    def test_close_object_labels_do_not_overlap(self) -> None:
        image = Image.new("RGB", (160, 120), "white")
        draw = ImageDraw.Draw(image)
        occupied: list[tuple[int, int, int, int]] = []
        box_a = _object_label(
            draw, np.array([72.0, 60.0]), OBJECT_A_LABEL,
            fill=MAGENTA, image_size=image.size, prefer_below=False,
            occupied_boxes=occupied,
        )
        box_b = _object_label(
            draw, np.array([80.0, 60.0]), OBJECT_B_LABEL,
            fill=CYAN, image_size=image.size, prefer_below=True,
            occupied_boxes=occupied,
        )
        overlap_width = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
        overlap_height = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
        self.assertEqual(overlap_width * overlap_height, 0)


if __name__ == "__main__":
    unittest.main()
