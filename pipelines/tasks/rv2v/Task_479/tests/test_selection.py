from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.selection import validate_selection_rows  # noqa: E402


class SelectionTest(unittest.TestCase):
    def test_gate_b_selection_is_exact_and_unique(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "design" / "2026-09-07_gate-b-selection.json").read_text()
        )
        rows = data["samples"]
        self.assertEqual(len(rows), 8)
        self.assertEqual([row["ordinal"] for row in rows], list(range(8)))
        self.assertEqual(len({row["pair_id"] for row in rows}), 8)
        digest = re.compile(r"^[0-9a-f]{64}$")
        for row in rows:
            self.assertRegex(row["source_crop_sha256"], digest)
            self.assertRegex(row["reference_crop_sha256"], digest)

    def test_generator_selection_validator_is_not_gate_b_size_locked(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "design" / "2026-09-07_gate-b-selection.json").read_text()
        )
        rows = data["samples"]
        expanded = {"samples": [
            {**rows[0], "ordinal": 1000, "pair_id": "full-pair-1000"},
            {**rows[1], "ordinal": 1001, "pair_id": "full-pair-1001"},
        ]}
        self.assertEqual(validate_selection_rows(expanded), expanded["samples"])

    def test_generator_selection_validator_rejects_duplicate_identity(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "design" / "2026-09-07_gate-b-selection.json").read_text()
        )
        duplicate = {"samples": [data["samples"][0], data["samples"][0]]}
        with self.assertRaisesRegex(ValueError, "duplicate ordinal"):
            validate_selection_rows(duplicate)


if __name__ == "__main__":
    unittest.main()
