from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPOSITORY))

from src.source import destination_sample_id, load_selection_manifest  # noqa: E402
from src.config import PROMPT  # noqa: E402


class Task88PipelineTests(unittest.TestCase):
    def test_prompt_explains_radar_visualization_semantics(self) -> None:
        self.assertIn("blank or background regions", PROMPT)
        self.assertIn("blue (weakest)", PROMPT)
        self.assertIn("red (strongest)", PROMPT)
        self.assertIn("rather than literal sky colors", PROMPT)
        self.assertIn("blank radar region has no cloud", PROMPT)

    def test_destination_identity_preserves_ordinal(self) -> None:
        self.assertEqual(
            destination_sample_id("Task_88_radar_echo_to_ground_sky_000012221"),
            "Task_88_radar_echo_and_initial_sky_to_ground_sky_000012221",
        )

    def test_bad_source_identity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            destination_sample_id("Task_89_radar_echo_to_ground_sky_000012221")

    def test_formal_selection_validates(self) -> None:
        manifest = load_selection_manifest(ROOT / "eval/2026-08-18_gate-b-selection.json")
        self.assertEqual(manifest["formal_validation_sample_count"], 8)

    def test_duplicate_selection_rejected(self) -> None:
        source = json.loads(
            (ROOT / "eval/2026-08-18_gate-b-selection.json").read_text(encoding="utf-8")
        )
        source["sample_ids"][1] = source["sample_ids"][0]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selection.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_selection_manifest(path)


if __name__ == "__main__":
    unittest.main()
