from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(ROOT))

from core.base import image_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    PIPELINE_VERSION,
    PROMPT,
    REFERENCE_HEIGHT,
    REFERENCE_VERSION,
    REFERENCE_WIDTH,
)
from src.pipeline.pipeline import _detect_contact_from_residuals  # noqa: E402
from src.pipeline.reference_card import (  # noqa: E402
    FOOTER,
    HEADER,
    PHASE_LABELS,
    SUBTITLE,
    render_reference_card,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Task384RV2VTest(unittest.TestCase):
    def test_reference_is_deterministic_answer_free_layout(self) -> None:
        self.assertEqual(PIPELINE_VERSION, "0.6.0")
        self.assertEqual(REFERENCE_VERSION, "task384-answer-free-ui-layout-v1")
        self.assertEqual(
            PHASE_LABELS,
            ("PRE-CONTACT", "CONTACT ONSET", "IN CONTACT", "POST-CONTACT"),
        )
        visible_copy = " ".join((HEADER, SUBTITLE, FOOTER, *PHASE_LABELS))
        self.assertIn("STYLE REFERENCE ONLY", visible_copy)
        self.assertIn("DO NOT COPY", visible_copy)
        self.assertNotRegex(visible_copy, re.compile(r"frame\s+[0-9]", re.I))
        self.assertNotRegex(visible_copy, re.compile(r"\bt\s*=\s*[0-9]", re.I))
        self.assertNotIn("GelSight", visible_copy)
        with tempfile.TemporaryDirectory(prefix="task384-reference-") as name:
            first = Path(name) / "first.png"
            second = Path(name) / "second.png"
            render_reference_card(first)
            render_reference_card(second)
            self.assertEqual(sha256(first), sha256(second))
            self.assertEqual(
                image_metadata(first),
                {"width": REFERENCE_WIDTH, "height": REFERENCE_HEIGHT},
            )

    def test_prompt_limits_reference_to_style_and_keeps_answer_inference(self) -> None:
        self.assertIn("Reference only for the general annotation layout", PROMPT)
        self.assertIn("placeholder positions are not an answer", PROMPT)
        self.assertIn("infer the first stable robot-object contact", PROMPT)
        self.assertNotIn("GelSight", PROMPT)

    def test_centered_release_ignores_persistent_raw_color_drift(self) -> None:
        raw = np.array([0.003] * 40 + [0.020] * 20 + [0.012] * 10, dtype=np.float32)
        centered = np.array(
            [0.003] * 40 + [0.020] * 20 + [0.004] * 10, dtype=np.float32
        )
        result = _detect_contact_from_residuals(raw, centered)
        self.assertEqual(result["stable_contact_onset_frame"], 40)
        self.assertEqual(result["stable_contact_release_frame"], 60)

    def test_ten_frames_are_required_for_stable_onset(self) -> None:
        raw = np.array([0.003] * 40 + [0.020] * 9 + [0.003] * 10, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "no stable contact onset"):
            _detect_contact_from_residuals(raw, raw.copy())

    def test_release_is_backdated_to_confirmed_low_response_run(self) -> None:
        raw = np.array(
            [0.003] * 20
            + [0.007] * 30
            + [0.024] * 20
            + [0.0092]
            + [0.0086] * 5
            + [0.0076] * 5,
            dtype=np.float32,
        )
        result = _detect_contact_from_residuals(raw, raw.copy())
        self.assertEqual(result["stable_contact_onset_frame"], 50)
        self.assertEqual(result["stable_contact_release_frame"], 71)


if __name__ == "__main__":
    unittest.main()
