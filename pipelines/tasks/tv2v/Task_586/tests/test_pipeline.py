from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.models import Candidate  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    generate_candidate,
    prompt_for_candidate,
    validate_sample_dir,
)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class PipelineTest(unittest.TestCase):
    def test_exact_suffix_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=640x360:rate=30000/1001",
                    "-t",
                    "6",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-y",
                    str(source),
                ],
                check=True,
            )
            candidate = Candidate(
                index=0,
                split="train",
                video_id="synthetic-rgb_front",
                sentence_id="synthetic_0",
                sentence_name="synthetic_0-1-rgb_front",
                start_seconds=0.5,
                end_seconds=4.5625,
                sentence="Synthetic sentence.",
                target_frames=65,
                split_frame=32,
                annotation_s3_uri="s3://example/annotation.tsv",
                annotation_version_id="annotation-version",
                annotation_sha256="a" * 64,
                source_archive_path="train_raw_videos/archive.zip",
                source_archive_size=source.stat().st_size,
                source_archive_git_oid="b" * 40,
                source_member="synthetic-rgb_front.mp4",
                source_member_size=source.stat().st_size,
                source_member_crc32="12345678",
            )
            output = root / "output"
            commit = "c" * 40
            staged_source = {
                "s3_uri": "s3://example/source.mp4",
                "version_id": "source-version",
                "sha256": "b" * 64,
                "size": source.stat().st_size,
            }
            first = generate_candidate(
                candidate,
                source=staged_source,
                source_path=source,
                output_root=output,
                commit=commit,
                candidate_inventory_sha256="d" * 64,
                source_inventory_sha256="e" * 64,
            )
            self.assertEqual(first["state"], "generated")
            self.assertEqual(first["target_frames"], 65)
            self.assertEqual(first["input_frames"], 33)
            self.assertEqual(
                (output / candidate.sample_id / "prompt.txt").read_text(
                    encoding="utf-8"
                ),
                prompt_for_candidate(candidate),
            )
            self.assertIn(
                "English sentence to sign:\nSynthetic sentence.\n\n"
                "The Input video shows only the latter part of this sentence in "
                "sign language. Use the English sentence above to reconstruct "
                "the missing earlier signing and output the complete signed "
                "sentence.",
                prompt_for_candidate(candidate),
            )
            second = generate_candidate(
                candidate,
                source=staged_source,
                source_path=source,
                output_root=output,
                commit=commit,
                candidate_inventory_sha256="d" * 64,
                source_inventory_sha256="e" * 64,
            )
            self.assertEqual(second["state"], "verified-existing")
            self.assertEqual(first["files"], second["files"])
            validate_sample_dir(
                output / candidate.sample_id,
                candidate=candidate,
                source=staged_source,
                expected_commit=commit,
                candidate_inventory_sha256="d" * 64,
                source_inventory_sha256="e" * 64,
            )


if __name__ == "__main__":
    unittest.main()
