from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample_directory  # noqa: E402
from src.generator import config  # noqa: E402
from src.generator.generator import _generate_one, validate_sample  # noqa: E402
from src.generator.render import render_frame_bytes  # noqa: E402


COMMIT = "1" * 40


class ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _generate(self, candidate_index: int = 0) -> Path:
        action, audit = _generate_one(
            output_root=self.root,
            candidate_index=candidate_index,
            commit=COMMIT,
            profile_name="preview",
            ffmpeg="ffmpeg",
            ffprobe="ffprobe",
        )
        self.assertEqual(action, "generated")
        self.assertEqual(audit["status"], "PASS")
        return self.root / config.sample_id(candidate_index)

    def test_valid_sample_and_existing_resume_are_read_only(self) -> None:
        sample = self._generate()
        before = {path.name: path.read_bytes() for path in sample.iterdir()}
        action, audit = _generate_one(
            output_root=self.root,
            candidate_index=0,
            commit=COMMIT,
            profile_name="preview",
            ffmpeg="ffmpeg",
            ffprobe="ffprobe",
        )
        after = {path.name: path.read_bytes() for path in sample.iterdir()}
        self.assertEqual(action, "verified-existing")
        self.assertEqual(audit["status"], "PASS")
        self.assertEqual(before, after)

    def test_metadata_tamper_fails_instead_of_overwriting(self) -> None:
        sample = self._generate()
        metadata_path = sample / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["optional"]["shift_minutes"] = 999
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaises(ValueError):
            _generate_one(
                output_root=self.root,
                candidate_index=0,
                commit=COMMIT,
                profile_name="preview",
                ffmpeg="ffmpeg",
                ffprobe="ffprobe",
            )

    def test_no_op_media_fails_semantic_validation(self) -> None:
        sample = self._generate()
        shutil.copyfile(
            sample / "input_video.mp4", sample / "target_video.mp4"
        )
        with self.assertRaises(ValueError):
            validate_sample(
                sample,
                candidate_index=0,
                commit=COMMIT,
                profile_name="preview",
                ffmpeg="ffmpeg",
                ffprobe="ffprobe",
            )

    def test_exact_four_file_contract_rejects_extra_directory(self) -> None:
        sample = self._generate()
        (sample / "extra").mkdir()
        with self.assertRaisesRegex(ValueError, "exactly four"):
            validate_sample_directory(sample)

    def test_render_is_deterministic_and_role_specific(self) -> None:
        first = render_frame_bytes(0, "input", 0, "preview")
        second = render_frame_bytes(0, "input", 0, "preview")
        target = render_frame_bytes(0, "target", 0, "preview")
        self.assertEqual(first, second)
        self.assertNotEqual(first, target)
        profile = config.render_profile("preview")
        self.assertEqual(
            len(first), int(profile["width"]) * int(profile["height"]) * 3
        )


if __name__ == "__main__":
    unittest.main()
