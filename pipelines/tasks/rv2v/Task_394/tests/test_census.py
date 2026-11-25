from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.census import (  # noqa: E402
    adapter_contract,
    build_candidates,
    digest,
    family_for,
    split_for,
)
from pipeline.config import (  # noqa: E402
    EXPECTED_CANDIDATE_COUNT,
    TASK_FULL_ID,
)


class CensusTests(unittest.TestCase):
    def test_family_and_split_are_source_family_scoped(self) -> None:
        self.assertEqual(family_for("zurich_city_04_f"), "zurich_city_04")
        self.assertEqual(split_for("zurich_city_04_f"), "validation")
        self.assertEqual(split_for("zurich_city_00_b"), "test")
        self.assertEqual(split_for("zurich_city_02_c"), "train")
        with self.assertRaisesRegex(RuntimeError, "unexpected DSEC sequence"):
            family_for("bad")

    def test_candidate_order_is_deterministic_and_nonoverlapping(self) -> None:
        rows = [
            {
                "sequence": "zurich_city_02_a",
                "family": "zurich_city_02",
                "split": "train",
                "timestamps": list(range(1000, 61000, 1000)),
            },
            {
                "sequence": "thun_00_a",
                "family": "thun_00",
                "split": "validation",
                "timestamps": list(range(500, 30500, 1000)),
            },
        ]
        candidates = build_candidates(rows)
        self.assertEqual(len(candidates), 3)
        self.assertEqual(candidates[0]["sequence"], "thun_00_a")
        self.assertEqual(candidates[0]["start_disparity_ordinal"], 0)
        self.assertEqual(candidates[1]["sequence"], "zurich_city_02_a")
        self.assertEqual(candidates[1]["start_disparity_ordinal"], 0)
        self.assertEqual(candidates[2]["start_disparity_ordinal"], 30)
        for ordinal, candidate in enumerate(candidates):
            self.assertEqual(candidate["ordinal"], ordinal)
            self.assertEqual(
                candidate["sample_id"],
                f"{TASK_FULL_ID}_{ordinal:09d}",
            )
            self.assertEqual(candidate["frame_count"], 30)

    def test_adapter_contract_digest_is_self_consistent(self) -> None:
        value = adapter_contract()
        observed = value["adapter_contract_sha256"]
        unsigned = deepcopy(value)
        del unsigned["adapter_contract_sha256"]
        self.assertEqual(observed, digest(unsigned))
        self.assertEqual(value["temporal_policy"]["overlap"], 0)
        self.assertEqual(value["render_policy"]["invalid_color"], "black")

    def test_frozen_gate_a_v2_is_complete_and_collision_free(self) -> None:
        root = TASK_ROOT / "design" / "2026-08-31_gate-a-census-v2"
        gate_a = json.loads((root / "gate-a-summary.json").read_text())
        census = json.loads((root / "dsec-census.json").read_text())
        self.assertEqual(gate_a["full_expected_units"], EXPECTED_CANDIDATE_COUNT)
        self.assertEqual(
            gate_a["summary"]["split_candidate_counts"],
            {"train": 701, "validation": 84, "test": 77},
        )
        samples = census["candidates"]
        self.assertEqual(len(samples), EXPECTED_CANDIDATE_COUNT)
        self.assertEqual(len({row["sample_id"] for row in samples}), len(samples))
        self.assertEqual(
            len({row["source_sample_id"] for row in samples}),
            len(samples),
        )
        family_splits: dict[str, set[str]] = {}
        for row in samples:
            family_splits.setdefault(row["family"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in family_splits.values()))


if __name__ == "__main__":
    unittest.main()
