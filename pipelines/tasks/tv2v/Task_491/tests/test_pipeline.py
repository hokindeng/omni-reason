from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import MINIMUM_IDENTITY_PIXELS, PALETTE, PROMPT
from src.pipeline.pipeline import (
    colorize, eligibility, identity_order, longest_internal_gap, select_ordinals,
)


def sample_with_masks(masks: np.ndarray, assets: list[str]) -> dict:
    return {
        "video": np.full((*masks.shape, 3), 127, dtype=np.uint8),
        "segmentations": masks,
        "height": 256,
        "width": 256,
        "num_frames": 24,
        "num_instances": len(assets),
        "video_name": "fixture",
        "asset_ids": assets,
        "record_sha256": "0" * 64,
    }


class PipelineTests(unittest.TestCase):
    def test_prompt_freezes_task_contract(self) -> None:
        for phrase in (
            "visible object instance segmentation",
            "pure black RGB(0,0,0)",
            "at least 16 visible pixels",
            "left to right",
            "top to bottom",
            "temporary occlusion",
            "do not hallucinate hidden extent",
            "256x256",
            "12 fps",
            "24-frame",
        ):
            self.assertIn(phrase, PROMPT)
        self.assertEqual(MINIMUM_IDENTITY_PIXELS, 16)
        self.assertEqual(len(PALETTE), 24)
        self.assertEqual(len(set(PALETTE)), 24)

    def test_identity_order_uses_first_qualifying_frame_then_xy(self) -> None:
        masks = np.zeros((24, 256, 256), dtype=np.uint8)
        masks[0, 10:14, 100:104] = 1
        masks[0, 10:14, 20:24] = 2
        masks[1, 20:24, 5:9] = 3
        accepted, diagnostics = eligibility(sample_with_masks(masks, ["a", "b", "c"]))
        self.assertTrue(accepted)
        self.assertEqual(identity_order(masks, diagnostics), [2, 1, 3])

    def test_tiny_only_object_follows_qualifying_objects(self) -> None:
        masks = np.zeros((24, 256, 256), dtype=np.uint8)
        masks[0, 1:3, 1:3] = 1
        masks[1, 10:14, 10:14] = 2
        accepted, diagnostics = eligibility(sample_with_masks(masks, ["tiny", "normal"]))
        self.assertTrue(accepted)
        self.assertEqual(identity_order(masks, diagnostics), [2, 1])

    def test_duplicate_asset_with_long_internal_gap_is_excluded(self) -> None:
        masks = np.zeros((24, 256, 256), dtype=np.uint8)
        masks[:, 10:15, 10:15] = 1
        masks[0:5, 30:35, 30:35] = 2
        masks[8:, 30:35, 30:35] = 2
        accepted, diagnostics = eligibility(sample_with_masks(masks, ["same", "same"]))
        self.assertFalse(accepted)
        self.assertIn("duplicate_appearance_reidentification_ambiguity", diagnostics["exclusion_reasons"])
        self.assertEqual(longest_internal_gap(np.array([True, False, False, True])), 2)

    def test_unique_asset_reappearance_remains_eligible(self) -> None:
        masks = np.zeros((24, 256, 256), dtype=np.uint8)
        masks[:, 10:15, 10:15] = 1
        masks[0:5, 30:35, 30:35] = 2
        masks[8:, 30:35, 30:35] = 2
        accepted, _ = eligibility(sample_with_masks(masks, ["one", "two"]))
        self.assertTrue(accepted)

    def test_colorize_preserves_background_and_stable_identity(self) -> None:
        masks = np.zeros((2, 3, 3), dtype=np.uint8)
        masks[0, 0, 0] = 2
        masks[1, 2, 2] = 2
        masks[:, 1, 1] = 1
        target = colorize(masks, [2, 1])
        self.assertEqual(tuple(target[0, 0, 0]), PALETTE[0])
        self.assertEqual(tuple(target[1, 2, 2]), PALETTE[0])
        self.assertEqual(tuple(target[0, 1, 1]), PALETTE[1])
        self.assertEqual(tuple(target[0, 2, 2]), (0, 0, 0))

    def test_selection_rejects_duplicates_and_negative_values(self) -> None:
        self.assertEqual(select_ordinals([3, 1], None), [3, 1])
        self.assertEqual(select_ordinals(None, 3), [0, 1, 2])
        with self.assertRaises(ValueError):
            select_ordinals([1, 1], None)
        with self.assertRaises(ValueError):
            select_ordinals([-1], None)


if __name__ == "__main__":
    unittest.main()
