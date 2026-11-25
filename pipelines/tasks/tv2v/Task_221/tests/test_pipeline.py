from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    EXPECTED_FULL_UNITS,
    EXPECTED_SOURCE_UNITS,
    FALLBACK_REGRESSION_ORDINALS,
    GATE_B_ORDINALS,
    MARKER_EDGE_MARGIN_SOURCE_PIXELS,
    PRE_REPAIR_FALSE_NEGATIVE_ORDINALS,
    PRE_REPAIR_INCONSISTENT_CENTER_ORDINALS,
    PRE_REPAIR_PROJECTION_FAILURE_ORDINALS,
    PROMPT,
    SOURCE_QUALITY_CENSUS_DIGEST,
    SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS,
    SOURCE_QUALITY_RGB_MAX_THRESHOLD,
    VARIANTS,
)
from src.pipeline.pipeline import (
    CANONICAL_PROJECTION,
    CENTER_FALLBACK_THRESHOLD,
    INSTANCE_COLORS,
    annotation_eligibility,
    assign_display_ids,
    candidate_inventory,
    group_selected_refs,
    leader_line_endpoints,
    resolve_visible_centers,
    segmentation_statistics,
    select_ordinals,
    source_inventory,
    source_quality_statistics,
)


class PipelineTests(unittest.TestCase):
    def test_inventory_is_complete_and_zero_based(self) -> None:
        sources = source_inventory()
        self.assertEqual(len(sources), EXPECTED_SOURCE_UNITS)
        self.assertEqual(
            [item.source_ordinal for item in sources], list(range(EXPECTED_SOURCE_UNITS))
        )
        inventory = candidate_inventory()
        self.assertEqual(len(inventory), EXPECTED_FULL_UNITS)
        self.assertEqual([item.ordinal for item in inventory], list(range(EXPECTED_FULL_UNITS)))
        self.assertEqual(EXPECTED_FULL_UNITS, 58_803)
        self.assertTrue(
            set(item.source_ordinal for item in inventory).isdisjoint(
                SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS
            )
        )

    def test_first_round_covers_every_variant(self) -> None:
        inventory = candidate_inventory()
        self.assertEqual(tuple(item.variant for item in inventory[:6]), VARIANTS)
        self.assertTrue(all(item.split == "validation" for item in inventory[:6]))

    def test_gate_b_ordinals_bind_expected_variants(self) -> None:
        inventory = candidate_inventory()
        review_ordinals = GATE_B_ORDINALS[:6]
        self.assertEqual(
            {inventory[value].variant for value in review_ordinals}, set(VARIANTS)
        )

    def test_fallback_review_and_regression_census_is_frozen(self) -> None:
        self.assertEqual(GATE_B_ORDINALS, (2693, 133, 74, 3, 124, 29, 1227, 1395))
        self.assertEqual(len(PRE_REPAIR_INCONSISTENT_CENTER_ORDINALS), 13)
        self.assertEqual(len(PRE_REPAIR_FALSE_NEGATIVE_ORDINALS), 8)
        self.assertTrue(
            set(PRE_REPAIR_INCONSISTENT_CENTER_ORDINALS).isdisjoint(
                PRE_REPAIR_FALSE_NEGATIVE_ORDINALS
            )
        )
        self.assertEqual(
            set(PRE_REPAIR_PROJECTION_FAILURE_ORDINALS),
            set(PRE_REPAIR_INCONSISTENT_CENTER_ORDINALS)
            | set(PRE_REPAIR_FALSE_NEGATIVE_ORDINALS),
        )
        self.assertEqual(len(PRE_REPAIR_PROJECTION_FAILURE_ORDINALS), 21)
        self.assertEqual(len(set(PRE_REPAIR_PROJECTION_FAILURE_ORDINALS)), 21)
        self.assertEqual(len(FALLBACK_REGRESSION_ORDINALS), 29)
        self.assertTrue(set(GATE_B_ORDINALS).issubset(FALLBACK_REGRESSION_ORDINALS))

    def test_source_quality_filter_is_narrow_and_frozen(self) -> None:
        self.assertEqual(SOURCE_QUALITY_RGB_MAX_THRESHOLD, 16)
        self.assertEqual(len(SOURCE_QUALITY_EXCLUDED_SOURCE_ORDINALS), 18)
        self.assertEqual(
            SOURCE_QUALITY_CENSUS_DIGEST,
            "af392dee88c1294fdb07db19466c492042b03c7210657c43fab5cf0b0157ab16",
        )
        near_black = np.zeros((24, 128, 128, 3), dtype=np.uint8)
        near_black[..., 0] = 1
        dark_but_informative = near_black.copy()
        dark_but_informative[0, 0, 0] = 36
        self.assertLessEqual(
            source_quality_statistics({"video": near_black})["rgb_max"],
            SOURCE_QUALITY_RGB_MAX_THRESHOLD,
        )
        self.assertGreater(
            source_quality_statistics({"video": dark_but_informative})["rgb_max"],
            SOURCE_QUALITY_RGB_MAX_THRESHOLD,
        )

    def test_selection_rejects_collision_and_bounds(self) -> None:
        self.assertEqual(select_ordinals(10, [0, 9], None), [0, 9])
        with self.assertRaises(ValueError):
            select_ordinals(10, [1, 1], None)
        with self.assertRaises(ValueError):
            select_ordinals(10, [10], None)

    def test_sparse_selector_groups_only_requested_variant_splits(self) -> None:
        inventory = candidate_inventory()
        grouped = group_selected_refs(inventory, {108, 1227, 50003})
        observed = {
            ref.ordinal
            for refs in grouped.values()
            for ref in refs.values()
        }
        self.assertEqual(observed, {108, 1227, 50003})
        self.assertEqual(
            set(grouped),
            {(inventory[value].variant, inventory[value].split) for value in observed},
        )

    def test_prompt_freezes_output_contract(self) -> None:
        for phrase in (
            "official per-frame segmentation mask",
            "not from the separate instances.visibility field",
            "at least 20 source pixels",
            "at least 1 source pixel inside",
            "left to right",
            "top to bottom",
            "within 0.05 normalized image distance",
            "visible-segmentation centroid",
            "radius 4 output pixels",
            "RGB(255,205,70)",
            "RGB(230,230,110)",
            "((n - 1) modulo 8) + 1",
            "#9 repeats #1",
            "2-output-pixel leader line",
            "outline the label box in the same color",
            "cyan RGB(0,225,255)",
            "magenta RGB(255,75,220)",
            "rounded to two decimal places",
            "no object glyph on frames where the body is too small",
            "add only that header and no object glyphs",
            "512x512",
            "12 fps",
            "24 frames",
        ):
            self.assertIn(phrase, PROMPT)

    def test_display_id_palette_is_exact_and_cycles_after_eight(self) -> None:
        self.assertEqual(
            INSTANCE_COLORS,
            (
                (255, 205, 70),
                (95, 220, 135),
                (255, 125, 85),
                (130, 170, 255),
                (205, 130, 255),
                (255, 110, 160),
                (80, 220, 210),
                (230, 230, 110),
            ),
        )
        self.assertEqual(INSTANCE_COLORS[(9 - 1) % 8], INSTANCE_COLORS[0])
        self.assertEqual(INSTANCE_COLORS[(10 - 1) % 8], INSTANCE_COLORS[1])

    def test_projection_convention_is_frozen_from_reliable_full_census(self) -> None:
        self.assertEqual(CANONICAL_PROJECTION.quaternion_order, "wxyz")
        self.assertEqual(CANONICAL_PROJECTION.rotation_role, "camera_to_world")
        self.assertEqual(CANONICAL_PROJECTION.sign_x, -1)
        self.assertEqual(CANONICAL_PROJECTION.sign_y, 1)

    def test_display_ids_follow_first_appearance_then_xy(self) -> None:
        centers = np.array(
            [
                [[0.80, 0.20], [0.75, 0.20], [0.70, 0.20]],
                [[0.20, 0.90], [0.25, 0.90], [0.30, 0.90]],
                [[0.10, 0.10], [0.10, 0.10], [0.15, 0.10]],
                [[0.20, 0.30], [0.25, 0.30], [0.30, 0.30]],
                [[0.50, 0.50], [0.50, 0.50], [0.50, 0.50]],
            ],
            dtype=np.float64,
        )
        eligible = np.array(
            [
                [True, True, True],
                [True, False, True],
                [False, True, True],
                [True, True, True],
                [False, False, False],
            ],
            dtype=bool,
        )
        display_ids, assignments = assign_display_ids(centers, eligible)
        self.assertEqual(display_ids, {3: 1, 1: 2, 0: 3, 2: 4})
        self.assertEqual(
            [item["first_annotation_eligible_frame"] for item in assignments],
            [0, 0, 0, 1],
        )
        self.assertEqual(
            [item["source_instance_index"] for item in assignments], [3, 1, 0, 2]
        )

    def test_display_id_tie_break_is_source_index(self) -> None:
        centers = np.full((2, 1, 2), 0.5, dtype=np.float64)
        eligible = np.ones((2, 1), dtype=bool)
        display_ids, _ = assign_display_ids(centers, eligible)
        self.assertEqual(display_ids, {0: 1, 1: 2})

    def test_segmentation_pixels_not_visibility_define_eligibility(self) -> None:
        segmentation = np.zeros((2, 128, 128), dtype=np.uint8)
        segmentation[0, 20:23, 20:26] = 1
        segmentation[0, 23, 20] = 1  # 19 pixels; visibility may still claim 100.
        segmentation[1, 20:24, 20:25] = 1  # 20 pixels; visibility may claim zero.
        counts, centroids = segmentation_statistics(segmentation, 1)
        sample = {
            "segmentations": segmentation[..., None],
            "instances": {
                "image_positions": centroids.copy(),
                "visibility": np.array([[100.0, 0.0]], dtype=np.float64),
            },
        }
        centers, _ = resolve_visible_centers(sample, counts, centroids)
        threshold, _, eligible = annotation_eligibility(counts, centers)
        self.assertEqual(counts.tolist(), [[19, 20]])
        self.assertEqual(threshold.tolist(), [[False, True]])
        self.assertEqual(eligible.tolist(), [[False, True]])

    def test_edge_margin_delays_id_until_complete_marker_fits(self) -> None:
        centers = np.array(
            [[[0.0, 0.5], [1.0 / 127.0, 0.5], [2.0 / 127.0, 0.5]]],
            dtype=np.float64,
        )
        counts = np.full((1, 3), 20, dtype=np.int64)
        _, distances, eligible = annotation_eligibility(counts, centers)
        self.assertEqual(MARKER_EDGE_MARGIN_SOURCE_PIXELS, 1.0)
        self.assertFalse(bool(eligible[0, 0]))
        self.assertTrue(bool(eligible[0, 1]))
        display_ids, assignments = assign_display_ids(
            centers, eligible, counts, distances
        )
        self.assertEqual(display_ids, {0: 1})
        self.assertEqual(assignments[0]["first_annotation_eligible_frame"], 1)
        self.assertEqual(assignments[0]["first_visible_segmentation_pixels"], 20)
        self.assertAlmostEqual(
            assignments[0]["first_center_edge_distance_source_pixels"], 1.0
        )

    def test_label_leader_starts_outside_marker_and_ends_at_box(self) -> None:
        start, end = leader_line_endpoints((100.0, 100.0), (120.0, 90.0, 160.0, 110.0))
        self.assertEqual(start, (105.0, 100.0))
        self.assertEqual(end, (120.0, 100.0))

    def test_visible_centers_fall_back_for_invalid_offscreen_or_distant_official_points(self) -> None:
        segmentation = np.zeros((1, 10, 10, 1), dtype=np.uint8)
        segmentation[0, :5, :5, 0] = 1
        segmentation[0, 5:, 5:, 0] = 2
        sample = {
            "segmentations": segmentation,
            "instances": {
                "image_positions": np.array(
                    [[[7.0, 3.0]], [[np.nan, np.nan]]], dtype=np.float64
                ),
                "visibility": np.array([[25.0], [25.0]], dtype=np.float64),
            },
        }
        centers, diagnostics = resolve_visible_centers(sample)
        expected = np.array([[[2.0 / 9.0, 2.0 / 9.0]], [[7.0 / 9.0, 7.0 / 9.0]]])
        np.testing.assert_allclose(centers, expected)
        self.assertEqual(diagnostics["visible_center_fallback_frame_count"], 2)
        self.assertEqual(diagnostics["visible_center_official_frame_count"], 0)
        self.assertEqual(diagnostics["visible_center_unresolved_frame_count"], 0)

    def test_visible_centers_keep_consistent_official_points(self) -> None:
        segmentation = np.ones((1, 10, 10, 1), dtype=np.uint8)
        official = np.array([[[0.51, 0.49]]], dtype=np.float64)
        sample = {
            "segmentations": segmentation,
            "instances": {
                "image_positions": official,
                "visibility": np.array([[100.0]], dtype=np.float64),
            },
        }
        centers, diagnostics = resolve_visible_centers(sample)
        np.testing.assert_array_equal(centers, official)
        self.assertEqual(CENTER_FALLBACK_THRESHOLD, 0.05)
        self.assertEqual(diagnostics["visible_center_official_frame_count"], 1)
        self.assertEqual(diagnostics["visible_center_fallback_frame_count"], 0)


if __name__ == "__main__":
    unittest.main()
