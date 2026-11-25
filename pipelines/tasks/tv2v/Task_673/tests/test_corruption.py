from __future__ import annotations

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.corruption import FPS, FRAMES, permutation, source_start
from src.pipeline.pipeline import prompt_for


class CorruptionContractTest(unittest.TestCase):
    def test_all_modes_preserve_every_frame_once_and_change_order(self) -> None:
        modes = set()
        positions = set()
        lengths = set()
        for ordinal in range(100):
            with self.subTest(ordinal=ordinal):
                order, detail = permutation(ordinal)
                self.assertEqual((FPS, FRAMES), (30, 180))
                self.assertEqual(len(order), FRAMES)
                self.assertEqual(sorted(order), list(range(FRAMES)))
                self.assertNotEqual(order, list(range(FRAMES)))
                self.assertEqual((order, detail), permutation(ordinal))
                modes.add(detail["mode"])
                positions.add(tuple(start for start, _ in detail["blocks"]))
                lengths.add(tuple(end - start for start, end in detail["blocks"]))
                for start, end in detail["blocks"]:
                    self.assertGreaterEqual(end - start, FPS)
                    self.assertLessEqual(end - start, 3 * FPS)
                if detail["mode"] == "swap":
                    self.assertLessEqual(detail["blocks"][0][1], detail["blocks"][1][0])
                if detail["mode"] == "shuffle":
                    self.assertEqual(len(detail["blocks"]), 3)
                    self.assertTrue(all(end - start == FPS for start, end in detail["blocks"]))
        self.assertEqual(modes, {"reverse", "swap", "shuffle"})
        self.assertGreater(len(positions), 30)
        self.assertGreater(len(lengths), 20)

    def test_source_window_is_exact_six_seconds_and_stable(self) -> None:
        for ordinal, frames in ((31, 375), (307, 431), (186, 2731)):
            start = source_start(ordinal, frames)
            self.assertEqual(start, source_start(ordinal, frames))
            self.assertEqual(start % 2, 0)
            self.assertGreaterEqual(start, 0)
            self.assertLessEqual(start + 360, frames)
        with self.assertRaises(ValueError):
            source_start(1, 359)

    def test_prompt_gives_boundaries_without_disclosing_transform(self) -> None:
        prompts = set()
        for ordinal in (2280, 9411, 31, 728, 566, 307, 1292, 13943):
            _, detail = permutation(ordinal)
            prompt = prompt_for(detail)
            self.assertIn("30 FPS", prompt)
            boundaries = sorted({0, FRAMES, *(frame for block in detail["blocks"] for frame in block)})
            self.assertIn(", ".join(str(frame) for frame in boundaries), prompt)
            for label in ("reverse", "reversed", "swap", "exchanged", "shuffle", "reordered"):
                self.assertNotIn(label, prompt.lower())
            prompts.add(prompt)
        self.assertEqual(len(prompts), 8)


if __name__ == "__main__":
    unittest.main()
