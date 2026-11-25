from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "design"


class GateDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inventory_path = DESIGN / "2026-08-27_popsign-source-inventory.json"
        cls.inventory = json.loads(cls.inventory_path.read_text(encoding="utf-8"))
        cls.selection = json.loads(
            (DESIGN / "2026-08-27_gate-b-selection.json").read_text(encoding="utf-8")
        )

    def test_frozen_inventory_has_exact_unique_full_scope(self) -> None:
        labels = self.inventory["labels"]
        units = [record for label in labels for record in label["selected"]]
        self.assertEqual(len(labels), 50)
        self.assertEqual({len(label["selected"]) for label in labels}, {60})
        self.assertEqual(len(units), 3000)
        self.assertEqual({record["ordinal"] for record in units}, set(range(3000)))
        self.assertEqual(len({record["original_member"] for record in units}), 3000)

    def test_gate_b_selection_is_coverage_backed_and_inventory_bound(self) -> None:
        expected_criteria = {
            "shortest-caption",
            "longest-caption",
            "compound-caption",
            "fewest-participants",
            "most-participants",
            "smallest-tar",
            "largest-tar",
            "middle-vocabulary",
        }
        samples = self.selection["samples"]
        inventory_sha256 = hashlib.sha256(self.inventory_path.read_bytes()).hexdigest()
        self.assertEqual(self.selection["source_inventory_sha256"], inventory_sha256)
        self.assertEqual(len(samples), 8)
        self.assertEqual({sample["strata"][0] for sample in samples}, expected_criteria)
        self.assertEqual(len({sample["ordinal"] for sample in samples}), 8)
        self.assertEqual(len({sample["strata"][1] for sample in samples}), 8)
        compound = next(sample for sample in samples if sample["strata"][0] == "compound-caption")
        longest = next(sample for sample in samples if sample["strata"][0] == "longest-caption")
        self.assertIn("/", compound["display_label"])
        self.assertNotIn("/", longest["display_label"])


if __name__ == "__main__":
    unittest.main()
