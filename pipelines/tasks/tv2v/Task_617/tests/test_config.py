from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_candidate_population_and_identity_are_frozen(self) -> None:
        self.assertEqual(config.EXPECTED_FULL_SAMPLES, 1440)
        candidate_ids = [
            config.candidate_id(index)
            for index in range(config.EXPECTED_FULL_SAMPLES)
        ]
        sample_ids = [
            config.sample_id(index)
            for index in range(config.EXPECTED_FULL_SAMPLES)
        ]
        self.assertEqual(len(candidate_ids), len(set(candidate_ids)))
        self.assertEqual(len(sample_ids), len(set(sample_ids)))
        self.assertTrue(sample_ids[0].endswith("000000001"))
        self.assertTrue(sample_ids[-1].endswith("000001440"))

    def test_start_times_cover_twelve_hours_at_thirty_second_steps(self) -> None:
        observed = [
            config.candidate_mapping(index).start_time_seconds
            for index in range(config.EXPECTED_FULL_SAMPLES)
        ]
        self.assertEqual(
            observed,
            list(
                range(
                    0,
                    config.SECONDS_PER_CYCLE,
                    config.START_TIME_STEP_SECONDS,
                )
            ),
        )

    def test_shift_and_style_distributions_are_balanced(self) -> None:
        candidates = [
            config.candidate_mapping(index)
            for index in range(config.EXPECTED_FULL_SAMPLES)
        ]
        self.assertEqual(
            Counter(item.shift_minutes for item in candidates),
            Counter({shift: 180 for shift in config.SHIFT_MINUTES}),
        )
        self.assertEqual(
            Counter(item.style.key for item in candidates),
            Counter({style.key: 360 for style in config.CLOCK_STYLES}),
        )

    def test_target_relation_preserves_second_hand_phase(self) -> None:
        for index in range(config.EXPECTED_FULL_SAMPLES):
            candidate = config.candidate_mapping(index)
            self.assertEqual(
                candidate.target_time_seconds,
                (
                    candidate.start_time_seconds
                    + candidate.shift_minutes * 60
                )
                % config.SECONDS_PER_CYCLE,
            )
            self.assertEqual(
                candidate.start_time_seconds % 60,
                candidate.target_time_seconds % 60,
            )

    def test_prompt_is_exact_and_directional(self) -> None:
        forward = config.prompt(0)
        backward = config.prompt(4)
        self.assertIn("forward by 15 minutes", forward)
        self.assertIn("backward by 15 minutes", backward)
        for value in (forward, backward):
            self.assertTrue(value.endswith("ticking speed unchanged."))

    def test_gate_b_set_covers_every_shift_and_style(self) -> None:
        candidates = [
            config.candidate_mapping(index)
            for index in config.GATE_B_REVIEW_INDICES
        ]
        self.assertEqual(
            {item.shift_minutes for item in candidates}, set(config.SHIFT_MINUTES)
        )
        self.assertEqual(
            {item.style.key for item in candidates},
            {style.key for style in config.CLOCK_STYLES},
        )
        self.assertEqual(config.GATE_B_REVIEW_INDICES[0], 0)
        self.assertEqual(
            config.GATE_B_REVIEW_INDICES[-1],
            config.EXPECTED_FULL_SAMPLES - 1,
        )


if __name__ == "__main__":
    unittest.main()
