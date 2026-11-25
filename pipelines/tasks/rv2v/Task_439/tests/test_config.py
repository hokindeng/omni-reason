from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.pipeline.config import PROMPT, PipelineConfig


class PipelineConfigTest(unittest.TestCase):
    def test_mutually_exclusive_selection(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = PipelineConfig(Path(root), Path(root), "0" * 40, num_samples=1, candidate_indices=(1,))
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                config.validate()

    def test_duplicate_indices_fail(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            config = PipelineConfig(Path(root), Path(root), "0" * 40, candidate_indices=(2, 2))
            with self.assertRaisesRegex(ValueError, "unique"):
                config.validate()

    def test_prompt_defines_qualitative_overflow_panel(self) -> None:
        self.assertIn("supplied Reference video", PROMPT)
        self.assertIn("Infer the Input's status independently", PROMPT)
        self.assertIn("fixed visual legend", PROMPT)
        self.assertIn("never indicates or changes an active status", PROMPT)
        self.assertIn("does not provide the answer or a capacity progression", PROMPT)
        self.assertIn("SENSOR-ESTIMATED OVERFLOW STATUS", PROMPT)
        for label in ("SAFE", "WATCH", "NEAR FULL", "OVERFLOW"):
            self.assertIn(label, PROMPT)
        self.assertIn("Do not display milliliters", PROMPT)
        self.assertIn("or a motion heatmap", PROMPT)
        self.assertIn("do not add blur, pixelation, black boxes", PROMPT)
