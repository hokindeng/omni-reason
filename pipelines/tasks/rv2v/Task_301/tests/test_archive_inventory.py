import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.archive_inventory import (
    build_inventory,
    listed_paths,
    materialize,
)


def listing_paths(sequence_counts: dict[tuple[str, str], int]) -> list[str]:
    result = []
    for (split, sequence), count in sequence_counts.items():
        for tree in ("LRx4/UW", "LRx2/W", "HR/UW"):
            result.extend(
                f"RealMCVSR/{split}/{tree}/{sequence}/{index:04d}.png"
                for index in range(count)
            )
    return result


class ArchiveInventoryTest(unittest.TestCase):
    def test_stable_global_ordinals_and_windows(self) -> None:
        paths = listing_paths({
            ("train", "0002"): 4,
            ("valid", "0001"): 3,
            ("test", "0003"): 3,
        })
        entries = build_inventory(
            paths, frames_per_sample=3, enforce_official_counts=False
        )
        self.assertEqual(
            [(item.ordinal, item.source_sample_id) for item in entries],
            [
                (1, "train/0002/0000-0003"),
                (2, "valid/0001/0000-0003"),
                (3, "test/0003/0000-0003"),
            ],
        )

    def test_rejects_cross_role_drift(self) -> None:
        paths = listing_paths({("valid", "0001"): 3})
        paths.remove("RealMCVSR/valid/LRx2/W/0001/0002.png")
        with self.assertRaisesRegex(ValueError, "inventories differ"):
            build_inventory(
                paths, frames_per_sample=3, enforce_official_counts=False
            )

    def test_rejects_unsafe_sequence(self) -> None:
        paths = listing_paths({("valid", ".."): 3})
        with self.assertRaisesRegex(ValueError, "unexpected entry"):
            build_inventory(
                paths, frames_per_sample=3, enforce_official_counts=False
            )

    def test_materialize_binds_manifest_ordinal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = listing_paths({("valid", "0001"): 3})
            entry = build_inventory(
                paths, frames_per_sample=3, enforce_official_counts=False
            )[0]
            for source in paths:
                relative = source.removeprefix("RealMCVSR/")
                output = root / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(relative.encode())
            candidate = materialize(entry, root)
            self.assertEqual(candidate.ordinal, entry.ordinal)
            self.assertEqual(candidate.source_sample_id, entry.source_sample_id)

    def test_parses_7z_path_lines(self) -> None:
        text = "Path = archive.zip\n\nPath = RealMCVSR/valid/HR/UW/1/0000.png\n"
        self.assertEqual(
            listed_paths(text),
            ["archive.zip", "RealMCVSR/valid/HR/UW/1/0000.png"],
        )

    def test_ignores_7z_folder_blocks(self) -> None:
        text = """Path = RealMCVSR/valid/HR/UW/0001
Folder = +
"""
        self.assertEqual(listed_paths(text), [])


if __name__ == "__main__":
    unittest.main()
