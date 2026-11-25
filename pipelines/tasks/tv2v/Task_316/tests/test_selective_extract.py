"""Tests for secure, deterministic streaming extraction of selected members."""

import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "stream_extract_selected.py"
SPEC = importlib.util.spec_from_file_location("stream_extract_selected", SCRIPT_PATH)
EXTRACTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXTRACTOR)


def make_archive(path):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in (
            ("keep/first.txt", b"first"),
            ("skip/large.bin", b"x" * 1000),
            ("keep/second.txt", b"second"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = 123
            archive.addfile(info, io.BytesIO(payload))


def args_for(archive, members, output, sha256=None):
    return SimpleNamespace(
        url=archive.as_uri(),
        expected_bytes=archive.stat().st_size,
        expected_sha256=sha256 or hashlib.sha256(archive.read_bytes()).hexdigest(),
        output_dir=output,
        materialization_plan=None,
        members_file=members,
        archive_index=None,
        timeout_seconds=10,
        progress_interval_seconds=3600,
    )


class SelectiveExtractionTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archive = self.root / "source.tar.gz"
        make_archive(self.archive)
        self.members = self.root / "members.txt"
        self.members.write_text("keep/first.txt\nkeep/second.txt\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def test_extracts_only_selected_files_and_refuses_overwrite(self):
        output = self.root / "output"
        receipt = EXTRACTOR.extract(args_for(self.archive, self.members, output))
        self.assertEqual((output / "keep/first.txt").read_bytes(), b"first")
        self.assertEqual((output / "keep/second.txt").read_bytes(), b"second")
        self.assertFalse((output / "skip").exists())
        self.assertEqual(receipt["selected_member_count"], 2)
        loaded = json.loads((output / "extraction_receipt.json").read_text())
        unsigned = {key: value for key, value in loaded.items() if key != "receipt_digest"}
        self.assertEqual(loaded["receipt_digest"], EXTRACTOR.digest(unsigned))
        with self.assertRaises(FileExistsError):
            EXTRACTOR.extract(args_for(self.archive, self.members, output))

    def test_hash_failure_preserves_partial_and_does_not_publish(self):
        output = self.root / "bad-output"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            EXTRACTOR.extract(args_for(self.archive, self.members, output, "0" * 64))
        self.assertFalse(output.exists())
        self.assertTrue((self.root / ".bad-output.partial").is_dir())

    def test_rejects_unsafe_member_before_opening_archive(self):
        self.members.write_text("../escape.txt\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            EXTRACTOR.extract(args_for(self.archive, self.members, self.root / "unsafe"))
        self.assertFalse((self.root / "unsafe").exists())


if __name__ == "__main__":
    unittest.main()
