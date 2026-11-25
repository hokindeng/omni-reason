"""Tests for atomic generic tar census receipts."""

import hashlib
import importlib.util
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "census_tar_archive.py"
SPEC = importlib.util.spec_from_file_location("census_tar_archive", SCRIPT_PATH)
CENSUS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CENSUS)


def make_archive(path):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in (("one/a.json", b"a"), ("two/b.txt", b"bb")):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = 123
            archive.addfile(info, io.BytesIO(payload))


def arguments(archive, output, sha256=None):
    return SimpleNamespace(
        label="synthetic",
        url=archive.as_uri(),
        expected_bytes=archive.stat().st_size,
        expected_sha256=sha256 or hashlib.sha256(archive.read_bytes()).hexdigest(),
        output_dir=output,
        timeout_seconds=10,
        progress_interval_seconds=3600,
    )


class GenericTarCensusTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archive = self.root / "archive.tar.gz"
        make_archive(self.archive)

    def tearDown(self):
        self.temporary.cleanup()

    def test_censuses_exact_archive_and_refuses_overwrite(self):
        output = self.root / "census"
        summary = CENSUS.scan(arguments(self.archive, output))
        self.assertEqual(summary["file_count"], 2)
        self.assertEqual(summary["member_payload_bytes"], 3)
        self.assertEqual((output / "members.tsv").read_text().count("\n"), 3)
        with self.assertRaises(FileExistsError):
            CENSUS.scan(arguments(self.archive, output))

    def test_hash_mismatch_keeps_unpublished_partial(self):
        output = self.root / "bad"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            CENSUS.scan(arguments(self.archive, output, "0" * 64))
        self.assertFalse(output.exists())
        self.assertTrue((self.root / ".bad.partial").is_dir())


if __name__ == "__main__":
    unittest.main()
