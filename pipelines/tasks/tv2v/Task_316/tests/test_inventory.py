import unittest

from src.pipeline.config import AlignmentPolicy, WindowPolicy
from src.pipeline.inventory import (
    contiguous_windows,
    formal_sample_id,
    mano_record_passes,
    validate_candidate_identity_order,
    validate_selection_coverage,
    visual_record_passes,
)


class FormalInventoryTests(unittest.TestCase):
    def test_contiguous_windows_freezes_full_and_tail_boundaries(self):
        frames = list(range(0, 225))
        self.assertEqual(
            contiguous_windows(
                frames,
                tracked_first=0,
                tracked_last=224,
                rgb_frame_count=225,
            ),
            ((0, 81), (81, 162), (162, 225)),
        )

    def test_contiguous_windows_never_bridges_a_gap_or_short_tail(self):
        frames = list(range(0, 81)) + list(range(90, 149))
        self.assertEqual(
            contiguous_windows(
                frames,
                tracked_first=0,
                tracked_last=200,
                rgb_frame_count=201,
            ),
            ((0, 81),),
        )

    def test_contiguous_windows_rejects_non_task_stride(self):
        with self.assertRaisesRegex(ValueError, "window policy"):
            contiguous_windows(
                range(100),
                tracked_first=0,
                tracked_last=99,
                rgb_frame_count=100,
                policy=WindowPolicy(length=81, stride=40, minimum_tail=60),
            )

    def test_alignment_requires_bilateral_mano_and_one_visual_side(self):
        policy = AlignmentPolicy()
        mano = {
            "status": "measured",
            "left": {"median_error_mm": 15.0, "p95_error_mm": 40.0},
            "right": {"median_error_mm": 14.0, "p95_error_mm": 39.0},
        }
        visual = {
            "status": "measured",
            "visual_alignment": {
                "left": {
                    "matched_sample_frame_count": 2,
                    "median_error_px": 50.0,
                    "p95_error_px": 120.0,
                },
                "right": {
                    "matched_sample_frame_count": 0,
                    "median_error_px": None,
                    "p95_error_px": None,
                },
            },
        }
        self.assertTrue(mano_record_passes(mano, policy))
        self.assertTrue(visual_record_passes(visual, policy))
        mano["right"]["p95_error_mm"] = 40.001
        self.assertFalse(mano_record_passes(mano, policy))

    def test_formal_sample_id_is_task_scoped_opaque_ordinal(self):
        self.assertEqual(
            formal_sample_id(0),
            "Task_316_bimanual_object_mesh_contact_state_visualization_000000000",
        )
        self.assertEqual(
            formal_sample_id(849),
            "Task_316_bimanual_object_mesh_contact_state_visualization_000000849",
        )

    def test_formal_sample_id_rejects_invalid_ordinals(self):
        for value in (-1, 1_000_000_000, True, 1.5, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "candidate ordinal"):
                    formal_sample_id(value)

    def test_candidate_identity_order_requires_continuous_opaque_ids(self):
        candidates = [
            {"candidate_ordinal": ordinal, "sample_id": formal_sample_id(ordinal)}
            for ordinal in range(3)
        ]
        validate_candidate_identity_order(candidates)
        for field, value, message in (
            ("candidate_ordinal", 2, "ordinals are not continuous"),
            ("candidate_ordinal", False, "ordinals are not continuous"),
            ("sample_id", formal_sample_id(2), "differs from its ordinal"),
        ):
            with self.subTest(field=field, value=value):
                broken = [dict(candidate) for candidate in candidates]
                broken[1][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate_candidate_identity_order(broken)

    def test_selection_coverage_requires_opaque_selected_ids(self):
        first = formal_sample_id(3)
        second = formal_sample_id(8)
        selection = {
            "samples": [
                {"sample_id": first, "strata": ["contact", "occlusion"]},
                {"sample_id": second, "strata": ["contact"]},
            ],
            "coverage": {
                "contact": [first, second],
                "occlusion": [first],
            },
        }
        validate_selection_coverage(selection)
        selection["coverage"]["contact"][0] = "gigahands__content-derived-id"
        with self.assertRaisesRegex(ValueError, "selected opaque sample IDs"):
            validate_selection_coverage(selection)


if __name__ == "__main__":
    unittest.main()
