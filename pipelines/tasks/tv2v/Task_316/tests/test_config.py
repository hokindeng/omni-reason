import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_POLICY,
    ALIGNMENT_THRESHOLDS_FROZEN,
    CLASSIFICATION_THRESHOLDS_FROZEN,
    CONTACT_POLICY,
    MANO_REFINEMENT_MAX_JOINT_DISPLACEMENT_M,
    MANO_REFINEMENT_MAX_ROTATION_DEGREES,
    MINIMUM_TRIANGLE_AREA_M2,
    PIPELINE_VERSION,
    MASK_RGB_LEGEND,
    PROMPT_TEXT,
    PROMPT_FROZEN,
    RIGID_OBJECT_ALLOWLIST,
    RIGID_OBJECT_POLICY_FROZEN,
    SURFACE_PALETTE_RGB,
    WINDOW_POLICY,
    WINDOW_POLICY_FROZEN,
    rigid_object_identity_allowed,
)


class FrozenConfigurationTests(unittest.TestCase):
    def test_metric_contact_policy_is_frozen(self):
        self.assertTrue(CLASSIFICATION_THRESHOLDS_FROZEN)
        self.assertEqual(CONTACT_POLICY.contact_threshold_m, 0.005)
        self.assertEqual(CONTACT_POLICY.proximity_threshold_m, 0.020)

    def test_mesh_area_floor_and_version_are_explicit(self):
        self.assertEqual(MINIMUM_TRIANGLE_AREA_M2, 1e-10)
        self.assertEqual(PIPELINE_VERSION, "0.6.0")
        self.assertEqual(MANO_REFINEMENT_MAX_JOINT_DISPLACEMENT_M, 0.030)
        self.assertEqual(MANO_REFINEMENT_MAX_ROTATION_DEGREES, 10.0)

    def test_full_alignment_window_and_prompt_are_frozen(self):
        self.assertTrue(ALIGNMENT_THRESHOLDS_FROZEN)
        self.assertEqual(ALIGNMENT_POLICY.mano_median_error_max_mm, 15.0)
        self.assertEqual(ALIGNMENT_POLICY.mano_p95_error_max_mm, 40.0)
        self.assertEqual(ALIGNMENT_POLICY.visual_minimum_matched_frames, 2)
        self.assertEqual(ALIGNMENT_POLICY.visual_median_error_max_px, 50.0)
        self.assertEqual(ALIGNMENT_POLICY.visual_p95_error_max_px, 120.0)
        self.assertTrue(WINDOW_POLICY_FROZEN)
        self.assertEqual(
            (WINDOW_POLICY.length, WINDOW_POLICY.stride, WINDOW_POLICY.minimum_tail),
            (81, 81, 60),
        )
        self.assertTrue(PROMPT_FROZEN)
        self.assertNotIn("mesh", PROMPT_TEXT.lower())
        self.assertIn("specific rigid object selected for this sample", PROMPT_TEXT)
        self.assertIn("outlines", PROMPT_TEXT)
        self.assertIn(
            f"RGB mask colors before transparency compositing exactly: {MASK_RGB_LEGEND}",
            PROMPT_TEXT,
        )
        self.assertEqual(SURFACE_PALETTE_RGB[1], (80, 210, 60))
        self.assertEqual(SURFACE_PALETTE_RGB[2], (20, 120, 255))
        self.assertEqual(SURFACE_PALETTE_RGB[3], (255, 165, 20))

    def test_rigid_object_scope_is_explicit_and_frozen(self):
        self.assertTrue(RIGID_OBJECT_POLICY_FROZEN)
        self.assertEqual(len(RIGID_OBJECT_ALLOWLIST), 31)
        for identity in (
            "folder_glue_stick",
            "laptop_brush",
            "ukelele_scan",
            "zither_scan",
        ):
            self.assertTrue(rigid_object_identity_allowed(identity))
        for identity in (
            "baking_oven_open",
            "boxing_bag",
            "laptop",
            "letter_unfold_gen",
            "plant",
            "tablet_watch_worn",
        ):
            self.assertFalse(rigid_object_identity_allowed(identity))
        self.assertFalse(rigid_object_identity_allowed(None))


if __name__ == "__main__":
    unittest.main()
