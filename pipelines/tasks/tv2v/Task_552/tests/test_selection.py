from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

from src.pipeline.pipeline import validate_gate_b_selection  # noqa: E402
from src.pipeline.selection import (  # noqa: E402
    Place,
    assigned_split,
    choose_window_start,
    choose_options,
    select_frame_rows,
)


class FrameSelectionTest(unittest.TestCase):
    def test_selects_80_distinct_real_frames_across_eight_seconds(self) -> None:
        timestamps = [1000 + index / 20 for index in range(400)]
        selected = select_frame_rows(timestamps, 1003.0)
        self.assertEqual(len(selected), 80)
        self.assertEqual(len(set(selected)), 80)
        self.assertEqual(selected[0], 60)
        self.assertEqual(selected[-1], 218)
        self.assertTrue(
            all(right > left for left, right in zip(selected, selected[1:]))
        )

    def test_rejects_79_frames_instead_of_padding(self) -> None:
        with self.assertRaisesRegex(ValueError, "fewer than 80"):
            select_frame_rows([index / 10 for index in range(79)], 0.0)

    def test_rejects_timestamp_gap_instead_of_duplicating(self) -> None:
        timestamps = [index / 10 for index in range(35)] + [
            9 + index / 10 for index in range(100)
        ]
        with self.assertRaisesRegex(ValueError, "close enough|distinct"):
            select_frame_rows(timestamps, 0.0)

    def test_window_start_skips_gap_and_selects_valid_real_frames(self) -> None:
        timestamps = [index / 20 for index in range(120)] + [
            20 + index / 20 for index in range(300)
        ]
        start = choose_window_start(timestamps, [24.0])
        selected = select_frame_rows(timestamps, start)
        self.assertEqual(len(selected), 80)
        self.assertEqual(len(set(selected)), 80)
        self.assertGreaterEqual(start, 20.0)


class OptionSelectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.correct = Place("San Francisco", "United States", 37.7749, -122.4194)
        self.pool = [
            self.correct,
            Place("Oakland", "United States", 37.8044, -122.2712),
            Place("San Jose", "United States", 37.3382, -121.8863),
            Place("Sacramento", "United States", 38.5816, -121.4944),
            Place("Vancouver", "Canada", 49.2827, -123.1207),
            Place("Tijuana", "Mexico", 32.5149, -117.0382),
            Place("Tokyo", "Japan", 35.6762, 139.6503),
        ]

    def test_mixed_options_cover_city_similarity_and_far_control(self) -> None:
        labels = {
            "near_same_country": {"city": "Oakland", "country": "United States"},
            "similar_foreign": {"city": "Vancouver", "country": "Canada"},
            "far_foreign": {"city": "Tokyo", "country": "Japan"},
        }
        options, slot, roles = choose_options(self.correct, self.pool, labels, "ride-1")
        self.assertEqual(options[slot], self.correct)
        self.assertEqual(roles[slot], "correct")
        self.assertEqual(len({item.country for item in options}), 3)
        self.assertEqual(len({item.label for item in options}), 4)

    def test_rejects_option_set_without_same_country_city(self) -> None:
        labels = {
            "near_same_country": {"city": "Tijuana", "country": "Mexico"},
            "similar_foreign": {"city": "Vancouver", "country": "Canada"},
            "far_foreign": {"city": "Tokyo", "country": "Japan"},
        }
        with self.assertRaisesRegex(ValueError, "near_same_country"):
            choose_options(self.correct, self.pool, labels, "ride-2")

    def test_assigns_entire_robot_to_stable_split(self) -> None:
        self.assertEqual(assigned_split("robot-42"), assigned_split("robot-42"))
        self.assertIn(assigned_split("robot-42"), {"train", "validation", "test"})

    def test_proposed_gate_b_plan_balances_mixed_options_and_answer_slots(self) -> None:
        plan = json.loads(
            (TASK / "config/2026-09-20_gate-b-plan.json").read_text(encoding="utf-8")
        )
        places = [Place(**item) for item in plan["places"]]
        index = {item.label: item for item in places}
        rows = []
        for number, candidate in enumerate(plan["candidates"]):
            correct = index[
                (candidate["canonical_city"], candidate["canonical_country"])
            ]
            options, slot, roles = choose_options(
                correct, places, candidate["distractors"], str(candidate["ride_id"])
            )
            rows.append(
                {
                    "ride_id": str(candidate["ride_id"]),
                    "device_ref_id": f"robot-{number}",
                    "city": correct.city,
                    "country": correct.country,
                    "correct_index": slot,
                    "options": options,
                    "option_roles": roles,
                }
            )
        validate_gate_b_selection(rows)


if __name__ == "__main__":
    unittest.main()
