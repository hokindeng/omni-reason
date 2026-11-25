import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.outer_transport import discover_parts, unwrap_transport


class OuterTransportTest(unittest.TestCase):
    def make_outer(self, root: Path) -> Path:
        outer = root / "outer.zip"
        with ZipFile(outer, "w", allowZip64=True) as archive:
            archive.writestr("/", b"")
            archive.writestr("x/RealMCVSR.z01", b"a" * 19, ZIP_STORED)
            archive.writestr("x/RealMCVSR.z02", b"b" * 23, ZIP_STORED)
            archive.writestr("x/RealMCVSR.zip", b"c" * 29, ZIP_STORED)
        return outer

    def test_extract_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outer = self.make_outer(root)
            destination = root / "parts"
            first = unwrap_transport(outer, destination)
            self.assertEqual(
                [item["name"] for item in first["parts"]],
                ["RealMCVSR.z01", "RealMCVSR.z02", "RealMCVSR.zip"],
            )
            self.assertEqual(len(first["parts"][0]["sha256"]), 64)
            self.assertEqual(
                (destination / "RealMCVSR.z01").read_bytes(), b"a" * 19
            )
            second = unwrap_transport(outer, destination)
            self.assertTrue(all(
                item["status"] == "verified-existing" for item in second["parts"]
            ))

    def test_direct_extracts_before_punching_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outer = self.make_outer(root)
            destination = root / "parts"
            result = unwrap_transport(outer, destination, punch_source=True)
            self.assertTrue(all(
                item["source_payload_punched"] for item in result["parts"]
            ))
            self.assertEqual(
                (destination / "RealMCVSR.z02").read_bytes(), b"b" * 23
            )

    def test_rejects_divergent_existing_part(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outer = self.make_outer(root)
            destination = root / "parts"
            unwrap_transport(outer, destination)
            (destination / "RealMCVSR.z02").write_bytes(b"x" * 23)
            with self.assertRaisesRegex(ValueError, "wrong CRC"):
                unwrap_transport(outer, destination)

    def test_rejects_gap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            outer = Path(temporary) / "outer.zip"
            with ZipFile(outer, "w") as archive:
                archive.writestr("RealMCVSR.z01", b"a")
                archive.writestr("RealMCVSR.z03", b"b")
                archive.writestr("RealMCVSR.zip", b"c")
            with ZipFile(outer) as archive:
                with self.assertRaisesRegex(ValueError, "gap"):
                    discover_parts(archive)


if __name__ == "__main__":
    unittest.main()
