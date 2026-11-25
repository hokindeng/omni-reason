import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.source import discover_candidates


class SourceTest(unittest.TestCase):
    def make_sequence(
        self, root: Path, sequence: str, count: int = 5
    ) -> None:
        for relative in ("LRx4/UW", "LRx2/W", "HR/UW"):
            directory = root / "valid" / relative / sequence
            directory.mkdir(parents=True)
            for index in range(count):
                (directory / f"{index:04d}.png").write_bytes(
                    f"{relative}:{sequence}:{index}".encode()
                )

    def test_discovers_synchronized_nonoverlapping_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_sequence(root, "0002")
            self.make_sequence(root, "0001")
            candidates = discover_candidates(
                root, splits=("valid",), frames_per_sample=3
            )
            self.assertEqual(len(candidates), 2)
            self.assertEqual(
                [candidate.source_sample_id for candidate in candidates],
                ["valid/0001/0000-0003", "valid/0002/0000-0003"],
            )
            self.assertEqual([candidate.ordinal for candidate in candidates], [1, 2])

    def test_rejects_sequence_set_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_sequence(root, "0001")
            extra = root / "valid" / "LRx4" / "UW" / "0002"
            extra.mkdir(parents=True)
            (extra / "0000.png").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "sequence set mismatch"):
                discover_candidates(root, splits=("valid",), frames_per_sample=3)

    def test_rejects_frame_inventory_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_sequence(root, "0001")
            (root / "valid/LRx2/W/0001/0004.png").unlink()
            with self.assertRaisesRegex(ValueError, "frame inventory mismatch"):
                discover_candidates(root, splits=("valid",), frames_per_sample=3)

    def test_rejects_gap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_sequence(root, "0001")
            for relative in ("LRx4/UW", "LRx2/W", "HR/UW"):
                (root / "valid" / relative / "0001/0002.png").unlink()
            with self.assertRaisesRegex(ValueError, "not contiguous"):
                discover_candidates(root, splits=("valid",), frames_per_sample=3)


if __name__ == "__main__":
    unittest.main()
