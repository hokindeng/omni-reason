from __future__ import annotations

import unittest

from src.labels import build_amplitudes, normalize_opening


class LabelsTest(unittest.TestCase):
    def test_normalization_clamps_to_fixed_global_calibration(self) -> None:
        self.assertEqual(normalize_opening(-1_000), 0.0)
        self.assertEqual(normalize_opening(1_000), 1.0)
        self.assertAlmostEqual(normalize_opening(72.5), 0.5)

    def test_amplitude_records_contain_only_distance_and_amplitude(self) -> None:
        records = build_amplitudes([15.0, 72.5, 130.0])
        self.assertEqual(
            records,
            [
                {"amplitude": 0.0, "distance": 15.0},
                {"amplitude": 0.5, "distance": 72.5},
                {"amplitude": 1.0, "distance": 130.0},
            ],
        )


if __name__ == "__main__":
    unittest.main()
