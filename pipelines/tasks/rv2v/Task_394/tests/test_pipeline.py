from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "src"))

from core.base import validate_sample_directory  # noqa: E402
from pipeline.config import FRAME_COUNT, PROMPT, TASK_FULL_ID  # noqa: E402
from pipeline.generator import generate_candidate  # noqa: E402
from pipeline.media import colorize_disparity, sha256_file  # noqa: E402
from pipeline.raw import stage_sequence  # noqa: E402
from pipeline.selection import select_gate_b_candidates  # noqa: E402


COMMIT = "a" * 40
ADAPTER = "b" * 64


def _write_rgb(path: Path, value: int) -> None:
    image = np.full((12, 16, 3), value, dtype=np.uint8)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(path)


def _write_disparity(path: Path, value: int) -> None:
    image = np.full((12, 16), value, dtype=np.uint16)
    image[0, 0] = 0
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(path)


def _archive(destination: Path, source: Path) -> None:
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(source.glob("*.png")):
            handle.write(path, arcname=f"nested/rectified/{path.name}")


class PipelineTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[dict, Path]:
        fixture = root / "fixture"
        fixture.mkdir()
        left = fixture / "left"
        right = fixture / "right"
        disparity = fixture / "disparity"
        for directory in (left, right, disparity):
            directory.mkdir()
        for index in range(FRAME_COUNT):
            name = f"{index:06d}.png"
            _write_rgb(left / name, index)
            _write_rgb(right / name, 255 - index)
            _write_disparity(disparity / name, (index + 1) * 256)

        sequence = "synthetic_00_a"
        sequence_root = root / "raw" / "dsec" / "train" / sequence
        archives = sequence_root / "archives"
        archives.mkdir(parents=True)
        assets = {}
        for source_kind, directory in (
            ("images_rectified_left", left),
            ("images_rectified_right", right),
            ("disparity_image", disparity),
        ):
            archive = archives / f"{sequence}_{source_kind}.zip"
            _archive(archive, directory)
            assets[source_kind] = {
                "url": f"https://example.invalid/{archive.name}",
                "bytes": archive.stat().st_size,
                "etag": "",
                "last_modified": "",
            }
        timestamp_payload = "".join(f"{1000 + index * 100}\n" for index in range(FRAME_COUNT))
        timestamp_path = archives / f"{sequence}_disparity_timestamps.txt"
        timestamp_path.write_text(timestamp_payload, encoding="utf-8")
        assets["disparity_timestamps"] = {
            "url": "https://example.invalid/timestamps.txt",
            "bytes": timestamp_path.stat().st_size,
            "etag": "",
            "last_modified": "",
            "sha256": hashlib.sha256(timestamp_payload.encode()).hexdigest(),
            "frame_count": FRAME_COUNT,
        }
        row = {
            "sequence": sequence,
            "family": "synthetic_00",
            "split": "train",
            "frame_count": FRAME_COUNT,
            "candidate_count": 1,
            "remainder_frames": 0,
            "assets": assets,
        }
        first_raw = stage_sequence(row, root / "raw")
        second_raw = stage_sequence(row, root / "raw")
        self.assertEqual(first_raw, second_raw)
        candidate = {
            "ordinal": 0,
            "sample_id": f"{TASK_FULL_ID}_000000000",
            "source_id": "dsec",
            "source_dataset": "DSEC",
            "source_sample_id": (
                f"DSEC/train/{sequence}/disparity-ordinals/000000-000029"
            ),
            "sequence": sequence,
            "family": "synthetic_00",
            "split": "train",
            "start_disparity_ordinal": 0,
            "stop_disparity_ordinal_exclusive": FRAME_COUNT,
            "timestamp_start_us": 1000,
            "timestamp_end_us": 1000 + (FRAME_COUNT - 1) * 100,
            "frame_count": FRAME_COUNT,
        }
        return candidate, root / "raw"

    def test_colorize_uses_black_for_invalid_and_fixed_scale(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disparity.png"
            raw = np.array([[0, 192 * 256], [96 * 256, 256]], dtype=np.uint16)
            cv2.imwrite(str(path), raw)
            frame, statistics = colorize_disparity(path)
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertTrue(np.all(frame[0, 0] == 0))
            self.assertEqual(statistics["maximum_source_pixels"], 192.0)
            self.assertAlmostEqual(statistics["valid_fraction"], 0.75)

    def test_raw_stage_and_generation_are_create_only_and_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate, raw_root = self._fixture(root)
            output_root = root / "outputs"
            first = generate_candidate(
                candidate=candidate,
                raw_root=raw_root,
                output_root=output_root,
                source_uri="s3://example-task394-raw/synthetic_00_a/",
                pipeline_commit=COMMIT,
                adapter_contract_sha256=ADAPTER,
            )
            sample_root = output_root / candidate["sample_id"]
            self.assertEqual(first["status"], "generated")
            validation = validate_sample_directory(sample_root, expected_commit=COMMIT)
            self.assertEqual(validation["payload_object_count"], 5)
            self.assertEqual(
                (sample_root / "prompt.txt").read_text(encoding="utf-8"),
                PROMPT + "\n",
            )
            before = {
                path.relative_to(sample_root).as_posix(): sha256_file(path)
                for path in sample_root.rglob("*")
                if path.is_file()
            }
            second = generate_candidate(
                candidate=candidate,
                raw_root=raw_root,
                output_root=output_root,
                source_uri="s3://example-task394-raw/synthetic_00_a/",
                pipeline_commit=COMMIT,
                adapter_contract_sha256=ADAPTER,
            )
            after = {
                path.relative_to(sample_root).as_posix(): sha256_file(path)
                for path in sample_root.rglob("*")
                if path.is_file()
            }
            self.assertEqual(second["status"], "resumed-existing")
            self.assertEqual(before, after)
            with self.assertRaisesRegex(ValueError, "logical source identity drift"):
                generate_candidate(
                    candidate=candidate,
                    raw_root=raw_root,
                    output_root=output_root,
                    source_uri="s3://different-task394-raw/synthetic_00_a/",
                    pipeline_commit=COMMIT,
                    adapter_contract_sha256=ADAPTER,
                )
            with self.assertRaisesRegex(ValueError, "expected generation commit"):
                generate_candidate(
                    candidate=candidate,
                    raw_root=raw_root,
                    output_root=output_root,
                    source_uri="s3://example-task394-raw/synthetic_00_a/",
                    pipeline_commit="c" * 40,
                    adapter_contract_sha256=ADAPTER,
                )

    def test_gate_b_selection_is_small_split_coverage(self) -> None:
        gate_a = TASK_ROOT / "design" / "2026-08-31_gate-a-census-v2"
        inventory = json.loads(
            (gate_a / "dsec-source-inventory.json").read_text(encoding="utf-8")
        )
        census = json.loads(
            (gate_a / "dsec-census.json").read_text(encoding="utf-8")
        )
        result = select_gate_b_candidates(inventory, census)
        self.assertEqual(result["coverage_unit_count"], 8)
        self.assertEqual(result["source_sequence_count"], 3)
        self.assertEqual(
            {row["split"] for row in result["candidates"]},
            {"train", "validation", "test"},
        )
        self.assertEqual(
            [row["ordinal"] for row in result["candidates"]],
            [120, 122, 123, 284, 285, 286, 415, 428],
        )


if __name__ == "__main__":
    unittest.main()
