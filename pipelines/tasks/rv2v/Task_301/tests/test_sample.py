import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ROOT))

from core.base import validate_sample_directory
from core.sample import build_sample, verify_existing_sample
from src.config import RAW_PREFIX, SOURCE_ARCHIVE_SHA256
from src.source import discover_candidates


class SampleTest(unittest.TestCase):
    def make_sequence(self, root: Path) -> None:
        specs = (
            ("LRx4/UW", "64x48"),
            ("LRx2/W", "128x96"),
            ("HR/UW", "256x192"),
        )
        for relative, size in specs:
            directory = root / "valid" / relative / "0001"
            directory.mkdir(parents=True)
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate=30", "-frames:v", "4",
                    "-start_number", "0", "-threads", "1",
                    str(directory / "%04d.png"),
                ],
                check=True,
            )

    def test_builds_canonical_five_part_sample(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            self.make_sequence(dataset)
            candidate = discover_candidates(
                dataset, splits=("valid",), frames_per_sample=3
            )[0]
            output = build_sample(
                candidate=candidate,
                output_root=root / "output",
                pipeline_commit="a" * 40,
                source_archive_sha256=SOURCE_ARCHIVE_SHA256,
                source_uri=RAW_PREFIX + "RealMCVSR.zip",
            )
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {
                    "input_video.mp4",
                    "target_video.mp4",
                    "reference",
                    "prompt.txt",
                    "metadata.json",
                },
            )
            self.assertEqual(
                [path.name for path in (output / "reference").iterdir()],
                ["reference_video.mp4"],
            )
            validate_sample_directory(output, expected_commit="a" * 40)

    def test_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            self.make_sequence(dataset)
            candidate = discover_candidates(
                dataset, splits=("valid",), frames_per_sample=3
            )[0]
            kwargs = {
                "candidate": candidate,
                "output_root": root / "output",
                "pipeline_commit": "a" * 40,
                "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
                "source_uri": RAW_PREFIX + "RealMCVSR.zip",
            }
            output = build_sample(**kwargs)
            self.assertEqual(verify_existing_sample(**kwargs), output)
            with (output / "input_video.mp4").open("ab") as handle:
                handle.write(b"drift")
            with self.assertRaisesRegex(ValueError, "encoded payload drift"):
                verify_existing_sample(**kwargs)

            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                build_sample(**kwargs)

    def test_removes_only_new_sample_after_final_validation_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            self.make_sequence(dataset)
            candidate = discover_candidates(
                dataset, splits=("valid",), frames_per_sample=3
            )[0]
            output_root = root / "output"
            with mock.patch(
                "core.sample.validate_sample_directory",
                side_effect=ValueError("forced final validation failure"),
            ):
                with self.assertRaisesRegex(ValueError, "forced"):
                    build_sample(
                        candidate=candidate,
                        output_root=output_root,
                        pipeline_commit="a" * 40,
                        source_archive_sha256=SOURCE_ARCHIVE_SHA256,
                        source_uri=RAW_PREFIX + "RealMCVSR.zip",
                    )
            self.assertEqual(list(output_root.iterdir()), [])

    def test_rejects_non_raw_source_uri(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            self.make_sequence(dataset)
            candidate = discover_candidates(
                dataset, splits=("valid",), frames_per_sample=3
            )[0]
            with self.assertRaisesRegex(ValueError, "Task 301 Raw prefix"):
                build_sample(
                    candidate=candidate, output_root=root / "output",
                    pipeline_commit="a" * 40,
                    source_archive_sha256=SOURCE_ARCHIVE_SHA256,
                    source_uri="generator://RealMCVSR/valid/0001/0000-0003",
                )
    def test_rejects_wrong_s3_prefix(self) -> None:

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            self.make_sequence(dataset)
            candidate = discover_candidates(
                dataset, splits=("valid",), frames_per_sample=3
            )[0]
            with self.assertRaisesRegex(ValueError, "Task 301 Raw prefix"):
                build_sample(
                    candidate=candidate, output_root=root / "output",
                    pipeline_commit="a" * 40,
                    source_archive_sha256=SOURCE_ARCHIVE_SHA256,
                    source_uri="s3://wrong-bucket/raw/RealMCVSR.zip",
                )

if __name__ == "__main__":
    unittest.main()
