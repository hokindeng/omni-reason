from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.media import render_word_card  # noqa: E402


class MediaTests(unittest.TestCase):
    def test_word_card_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            root = Path(temporary_name)
            first = root / "first.png"
            second = root / "second.png"
            first_height = render_word_card("REFRIGERATOR", 1944, 2592, first)
            second_height = render_word_card("REFRIGERATOR", 1944, 2592, second)
            self.assertEqual(first_height, 518)
            self.assertEqual(second_height, first_height)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_word_card_rejects_unfrozen_whitespace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_name:
            with self.assertRaisesRegex(ValueError, "normalized printable"):
                render_word_card("NOT  FROZEN", 1944, 2592, Path(temporary_name) / "card.png")


if __name__ == "__main__":
    unittest.main()
