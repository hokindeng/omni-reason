import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.archive_inventory import InventoryEntry
from src.config import DATASET_USE_BOUNDARY, SOURCE_ARCHIVE_SHA256
from src.gate_b import load_inventory, required_members


class GateBTest(unittest.TestCase):
    def entries(self) -> list[InventoryEntry]:
        return [
            InventoryEntry(
                ordinal=index,
                split="valid",
                sequence=(
                    "0001" if index <= 2
                    else "0007" if index == 9
                    else f"{index - 1:04d}"
                ),
                frame_start=81 if index in (2, 9) else 0,
                frame_end_exclusive=162 if index in (2, 9) else 81,
                frame_names=tuple(
                    f"{frame:04d}.png"
                    for frame in range(
                        81 if index in (2, 9) else 0,
                        162 if index in (2, 9) else 81,
                    )
                ),
            )
            for index in range(1, 10)
        ]

    def write_manifest(self, path: Path) -> None:
        entries = self.entries()
        path.write_text(json.dumps({
            "schema_version": "task301-candidate-inventory/1",
            "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
            "dataset_use_boundary": DATASET_USE_BOUNDARY,
            "frames_per_sample": 81,
            "candidate_count": len(entries),
            "gate_b_sample_ids": [entry.sample_id for entry in entries[:8]],
            "entries": [
                {
                    "ordinal": entry.ordinal,
                    "split": entry.split,
                    "sequence": entry.sequence,
                    "frame_start": entry.frame_start,
                    "frame_end_exclusive": entry.frame_end_exclusive,
                    "frame_names": list(entry.frame_names),
                    "sample_id": entry.sample_id,
                    "source_sample_id": entry.source_sample_id,
                }
                for entry in entries
            ],
        }), encoding="utf-8")

    def test_loads_exact_eight_and_builds_members(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "inventory.json"
            self.write_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "sequence counts drift"):
                load_inventory(manifest)
            entries, selected, source_sha = load_inventory(
                manifest, enforce_official_counts=False
            )
            self.assertEqual(len(entries), 9)
            self.assertEqual(len(selected), 8)
            self.assertEqual(source_sha, SOURCE_ARCHIVE_SHA256)
            members = required_members(selected)
            self.assertEqual(len(members), 8 * 3 * 81)
            self.assertEqual(len(members), len(set(members)))

    def test_rejects_noncanonical_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "inventory.json"
            self.write_manifest(manifest)
            payload = json.loads(manifest.read_text())
            payload["gate_b_sample_ids"].reverse()
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "canonical first windows"):
                load_inventory(manifest, enforce_official_counts=False)

    def test_rejects_noncontiguous_ordinals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "inventory.json"
            self.write_manifest(manifest)
            payload = json.loads(manifest.read_text())
            payload["entries"][0]["ordinal"] = 9
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "sample ID drift"):
                load_inventory(manifest, enforce_official_counts=False)


if __name__ == "__main__":
    unittest.main()
