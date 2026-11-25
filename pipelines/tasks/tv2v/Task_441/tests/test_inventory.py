from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.inventory import inventory, select_ordinals  # noqa: E402


class InventoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name) / "BurstFlicker" / "BurstFlicker-S" / "train-resize"
        for ordinal in range(350):
            source_id = f"{ordinal:04d}"
            input_dir = root / "input" / source_id
            gt_dir = root / "gt" / source_id
            input_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)
            frame_count = 10 if ordinal < 338 else 9
            for frame in range(frame_count):
                (input_dir / f"frame_{frame:02d}.JPG").write_bytes(
                    f"input:{source_id}:{frame}".encode()
                )
            (gt_dir / "clean_00.JPG").write_bytes(f"gt:{source_id}".encode())
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_pinned_population_and_variants(self) -> None:
        result = inventory(self.root)
        self.assertEqual(result.document["source_count"], 350)
        self.assertEqual(result.document["eligible_source_count"], 337)
        self.assertEqual(result.document["excluded_count"], 13)
        self.assertEqual(len(result.candidates), 1_011)
        excluded = {item["source_id"]: item["reasons"] for item in result.document["excluded"]}
        self.assertIn("0195", excluded)
        self.assertTrue(any(reason.startswith("manual_exclusion=") for reason in excluded["0195"]))
        self.assertNotIn("0195", {candidate.source_id for candidate in result.candidates})
        self.assertEqual(result.candidates[0].window_start, 0)
        self.assertEqual(result.candidates[1].window_start, 2)
        self.assertEqual(result.candidates[1].band_axis, "vertical")
        self.assertEqual(result.candidates[2].window_start, 4)
        self.assertEqual(result.candidates[2].band_axis, "horizontal")

    def test_selection_is_strict(self) -> None:
        self.assertEqual(select_ordinals(10, "validation", [0, 9], None), (0, 9))
        self.assertEqual(select_ordinals(10, "validation", None, 3), (0, 1, 2))
        with self.assertRaises(ValueError):
            select_ordinals(10, "validation", [2, 2], None)
        with self.assertRaises(ValueError):
            select_ordinals(10, "full", [0], None)


if __name__ == "__main__":
    unittest.main()
