from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.pipeline.generator import _existing_sample  # noqa: E402


class ResumeSafetyTests(unittest.TestCase):
    def test_partial_existing_sample_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "Task_383_language_robot_video_matching_visualization_000000000"
            sample.mkdir()
            (sample / "prompt.txt").write_text("partial", encoding="utf-8")
            with self.assertRaises(ValueError):
                _existing_sample(sample, "0" * 40, "1" * 64)


if __name__ == "__main__":
    unittest.main()
