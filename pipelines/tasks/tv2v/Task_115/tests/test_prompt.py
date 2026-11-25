from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.prompt import (  # noqa: E402
    build_sample_prompt,
    prompt_sha256,
)
from src.pipeline.source import _nearest_valid_window_start  # noqa: E402


class SamplePromptTest(unittest.TestCase):
    def test_exact_sample_subset_uses_category_names(self) -> None:
        prompt = build_sample_prompt(
            (0, 1, 61, 255),
            {0: "others", 1: "wall", 61: "person"},
        )
        self.assertEqual(
            prompt.splitlines(),
            [
                "Perform semantic segmentation on every frame. Return a temporally aligned "
                "per-pixel VSPW label video. Use only these category colors for this sample:",
                "others | RGB(0, 0, 0)",
                "wall | RGB(128, 0, 0)",
                "person | RGB(61, 61, 61)",
                "unlabeled | RGB(0, 0, 0)",
                "Preserve frame count, order, timing, and geometry. Return no source-RGB "
                "overlay or audio.",
            ],
        )
        self.assertNotIn("0 |", prompt)
        self.assertNotIn("1 |", prompt)
        self.assertNotIn("61 |", prompt)
        self.assertNotIn("255 |", prompt)
        self.assertNotIn(".json", prompt)
        self.assertFalse(prompt.endswith("\n"))
        self.assertEqual(
            prompt_sha256(prompt),
            hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        )

    def test_rejects_empty_duplicate_unsorted_or_unknown_labels(self) -> None:
        for label_values in ((), (1, 1), (61, 1), (125,), (254,)):
            with self.subTest(label_values=label_values):
                with self.assertRaises(ValueError):
                    build_sample_prompt(
                        label_values,
                        {0: "others", 1: "wall", 61: "person"},
                    )

    def test_rejects_missing_category_name(self) -> None:
        with self.assertRaises(ValueError):
            build_sample_prompt((2,), {0: "others"})


class WindowSelectionTest(unittest.TestCase):
    def test_centered_window_is_preferred_when_valid(self) -> None:
        selected, centered = _nearest_valid_window_start(75, lambda _: True)
        self.assertEqual((selected, centered), (15, 15))

    def test_nearest_valid_window_falls_back_without_dropping_candidate(self) -> None:
        valid = [False] * 30 + [True] * 45
        selected, centered = _nearest_valid_window_start(75, valid.__getitem__)
        self.assertEqual(centered, 15)
        self.assertEqual(selected, 30)

    def test_no_valid_window_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "No 45-frame window"):
            _nearest_valid_window_start(60, lambda _: False)

if __name__ == "__main__":
    unittest.main()
