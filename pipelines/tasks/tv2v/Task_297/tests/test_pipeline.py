from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from src.pipeline.annotations import has_interaction_hand, select_window
from src.pipeline.config import (
    HEADER_FONT_PX,
    HEADER_HEIGHT,
    TIMELINE_BAR_HEIGHT,
    TIMELINE_TOP_MARGIN,
)
from src.pipeline.media import _render_header, _render_timeline
from src.pipeline.models import (
    Candidate,
    display_object_name,
    is_internal_object_label,
    prompt_object_reference,
)
from src.pipeline.pipeline import prompt_for, select_candidates
from src.pipeline.validation import select_validation_candidates


def candidate(index: int, **overrides: object) -> Candidate:
    values: dict[str, object] = {
        "index": index,
        "video_id": f"P01-video-{index}",
        "participant_id": "P01",
        "priming_object_id": str(index),
        "event_type": "start",
        "event_name": "pickup",
        "interaction_frame": 100,
        "primed_frame": 80,
        "prime_gap_seconds": 2 / 3,
        "association_id": f"association-{index}",
        "object_name": "coffee cup",
        "track_id": f"track-{index}",
        "endpoint_mask_id": f"mask-{index}",
        "endpoint_bbox": (10.0, 10.0, 30.0 + index, 30.0),
        "endpoint_fixture": None,
        "endpoint_3d_location": (0.0, 0.0, 0.0),
        "gaze_point_3d": (0.1, 0.1, 0.1),
        "window_start_frame": 50,
        "window_end_frame": 130,
        "num_frames": 81,
        "source_video_num_frames": 200,
        "hand_frames_present": 81,
        "left_hand_frames": 60,
        "right_hand_frames": 60,
        "any_hand_frames": 81,
        "hand_contours_member": f"contours_preds/P01-video-{index}.json",
        "endpoint_mask_member": f"masks/P01-video-{index}/mask-{index}.png",
        "source_video_uri": f"s3://example/P01-video-{index}.mp4",
    }
    values.update(overrides)
    return Candidate(**values)  # type: ignore[arg-type]


class WindowTests(unittest.TestCase):
    def test_target_81_window(self) -> None:
        self.assertEqual(select_window(255, 278, 5964), (226, 306))

    def test_boundary_shifts_without_padding(self) -> None:
        self.assertEqual(select_window(12, 20, 100), (0, 80))

    def test_long_priming_fails_short_policy(self) -> None:
        with self.assertRaisesRegex(ValueError, "long-priming"):
            select_window(100, 172, 1000)


class HandEligibilityTests(unittest.TestCase):
    def test_interaction_frame_requires_a_publisher_hand_side(self) -> None:
        self.assertFalse(has_interaction_hand({}))
        self.assertFalse(has_interaction_hand(None))
        self.assertTrue(has_interaction_hand({"left": {"counts": "x"}}))
        self.assertTrue(has_interaction_hand({"right": {"counts": "x"}}))


class GenerationSelectionTests(unittest.TestCase):
    def test_first_n_and_explicit_indexes(self) -> None:
        values = [candidate(index) for index in range(4)]
        self.assertEqual(
            [
                item.index
                for item in select_candidates(
                    values, num_samples=2, sample_indexes=None
                )
            ],
            [0, 1],
        )
        self.assertEqual(
            [
                item.index
                for item in select_candidates(
                    values, num_samples=None, sample_indexes=[3, 1]
                )
            ],
            [3, 1],
        )

    def test_duplicate_indexes_fail(self) -> None:
        values = [candidate(index) for index in range(4)]
        with self.assertRaisesRegex(ValueError, "unique"):
            select_candidates(values, num_samples=None, sample_indexes=[1, 1])

    def test_prompt_names_associated_object_without_overstating_event_relation(
        self,
    ) -> None:
        value = prompt_for(
            candidate(0, event_name="placement", object_name="  cupboard ")
        )
        self.assertTrue(
            value.startswith(
                "Visualize the gaze-primed interaction endpoint associated with the cupboard."
            )
        )
        self.assertNotIn("placement of cupboard", value)
        self.assertIn("semi-transparent cyan and magenta masks", value)
        self.assertIn("solid outline in the same color", value)
        self.assertIn("phase progression bar", value)
        self.assertIn("gray represents context", value)
        self.assertIn("amber represents gaze priming", value)
        self.assertIn("green represents placement", value)
        self.assertIn("Directly below it", value)
        self.assertIn("large, clear text at the top", value)
        self.assertIn(
            "semi-transparent yellow mask and a bold yellow bounding box", value
        )
        self.assertNotIn("publisher", value.lower())
        self.assertNotIn("rgb", value.lower())
        self.assertNotIn("dense object track", value.lower())

    def test_prompt_removes_source_instance_suffix(self) -> None:
        value = prompt_for(candidate(0, object_name="seasoning jar2"))
        self.assertTrue(
            value.startswith(
                "Visualize the gaze-primed interaction endpoint associated with the seasoning jar."
            )
        )
        self.assertNotIn("jar2", value)

    def test_display_object_name_preserves_source_semantics(self) -> None:
        self.assertEqual(display_object_name(" bowl2 "), "bowl")
        self.assertEqual(display_object_name("spice jar 6"), "spice jar")
        self.assertEqual(display_object_name("onion half5-2"), "onion half")
        self.assertEqual(display_object_name("Track 103"), "object")
        self.assertEqual(display_object_name("Track 146 (skipped)"), "object")
        self.assertEqual(display_object_name("Track white cup washed"), "object")
        self.assertEqual(display_object_name("item_27 (unlabeled)"), "object")
        self.assertEqual(display_object_name("unknown"), "object")
        self.assertEqual(display_object_name("unknown pan"), "pan")
        self.assertEqual(display_object_name("spice jar unknown"), "spice jar")
        self.assertEqual(display_object_name("knife 2 picked up"), "knife")
        self.assertEqual(
            display_object_name(
                "teaspoon picked from bottom of sink then gets combined"
            ),
            "teaspoon",
        )
        self.assertEqual(display_object_name("orange1 half"), "orange half")
        self.assertEqual(
            display_object_name("block of cheese2 packaging"),
            "block of cheese packaging",
        )
        self.assertEqual(
            display_object_name("v60 coffee filter"),
            "v60 coffee filter",
        )
        self.assertEqual(display_object_name("2% milk carton"), "2% milk carton")

    def test_internal_object_labels_are_event_aware_in_prompt(self) -> None:
        self.assertTrue(is_internal_object_label("Track 146 (skipped)"))
        self.assertTrue(is_internal_object_label("Track white cup washed"))
        self.assertTrue(is_internal_object_label("unknown"))
        self.assertEqual(
            prompt_object_reference("Track 146 (skipped)", "placement"),
            "the object being placed",
        )
        self.assertEqual(
            prompt_object_reference("item27", "pickup"),
            "the object being picked up",
        )
        self.assertEqual(
            prompt_object_reference("bowl2", "pickup"),
            "the bowl",
        )

    def test_placeholder_prompt_does_not_expose_internal_source_label(self) -> None:
        value = prompt_for(
            candidate(
                0,
                event_name="placement",
                object_name="Track 146 (skipped)",
            )
        )
        self.assertTrue(
            value.startswith(
                "Visualize the gaze-primed interaction endpoint associated "
                "with the object being placed."
            )
        )
        self.assertNotIn("Track 146", value)
        self.assertNotIn("skipped", value)


class RenderingTextTests(unittest.TestCase):
    def test_compact_header_keeps_only_large_object_and_phase_line(self) -> None:
        frame = np.zeros((1408, 1408, 3), dtype=np.uint8)
        with patch("src.pipeline.media._draw_text") as draw_text:
            _render_header(frame, candidate(0, object_name="bowl2"), 100)
        self.assertEqual(draw_text.call_count, 1)
        args = draw_text.call_args.args
        self.assertEqual(args[1], "OBJECT: BOWL   PHASE: PICKUP")
        self.assertEqual(args[3], HEADER_FONT_PX)

    def test_internal_label_header_uses_generic_object(self) -> None:
        frame = np.zeros((1408, 1408, 3), dtype=np.uint8)
        with patch("src.pipeline.media._draw_text") as draw_text:
            _render_header(
                frame,
                candidate(
                    0,
                    event_name="placement",
                    object_name="Track 146 (skipped)",
                ),
                100,
            )
        args = draw_text.call_args.args
        self.assertEqual(args[1], "OBJECT: OBJECT   PHASE: PLACEMENT")
        self.assertNotIn("TRACK", args[1])
        self.assertNotIn("SKIPPED", args[1])

    def test_timeline_is_unlabeled_and_sits_below_header(self) -> None:
        frame = np.zeros((1408, 1408, 3), dtype=np.uint8)
        with patch("src.pipeline.media._draw_text") as draw_text:
            _render_timeline(frame, candidate(0), 100)
        draw_text.assert_not_called()
        y0 = HEADER_HEIGHT + TIMELINE_TOP_MARGIN
        y1 = y0 + TIMELINE_BAR_HEIGHT
        self.assertTrue(np.any(frame[y0 : y1 + 1]))
        self.assertFalse(np.any(frame[-200:]))


class ValidationSelectionTests(unittest.TestCase):
    def test_eight_unique_risk_strata(self) -> None:
        values = [candidate(index) for index in range(12)]
        values[0] = candidate(0, window_start_frame=0)
        values[1] = candidate(
            1, any_hand_frames=1, left_hand_frames=1, right_hand_frames=0
        )
        values[2] = candidate(2, endpoint_bbox=(0.0, 0.0, 1.0, 1.0))
        values[3] = candidate(3, endpoint_bbox=(0.0, 0.0, 1000.0, 1000.0))
        values[4] = candidate(
            4, num_frames=96, window_end_frame=145, prime_gap_seconds=2.3
        )
        values[5] = candidate(
            5,
            event_type="end",
            event_name="placement",
            num_frames=96,
            window_end_frame=145,
            prime_gap_seconds=2.3,
        )
        values[6] = candidate(
            6,
            event_type="end",
            event_name="placement",
            object_name="Track 146 (skipped)",
        )
        values[7] = candidate(
            7,
            video_id=values[3].video_id,
            object_name="bowl",
            interaction_frame=111,
            window_start_frame=70,
            window_end_frame=150,
        )
        result = select_validation_candidates(values, "a" * 64)
        self.assertEqual(result["selection_count"], 8)
        indexes = [item["sample_index"] for item in result["selections"]]
        self.assertEqual(len(indexes), len(set(indexes)))
        self.assertEqual(
            {item["stratum"] for item in result["selections"]},
            {
                "source-boundary",
                "lowest-hand-coverage",
                "smallest-endpoint",
                "largest-endpoint",
                "maximum-window-pickup",
                "maximum-window-placement",
                "adjacent-associated-object",
                "internal-label-regression",
            },
        )


if __name__ == "__main__":
    unittest.main()
