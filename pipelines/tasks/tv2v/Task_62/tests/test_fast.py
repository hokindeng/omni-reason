"""Fast checks for the Task 62 Sintel and Dynamic Replica paths."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import SampleValidationError, sample_fingerprint  # noqa: E402
from src.pipeline.dynamic_replica import (  # noqa: E402
    PROMPT as DYNAMIC_REPLICA_PROMPT,
    candidates as dynamic_replica_candidates,
)
from src.pipeline.pipeline import (  # noqa: E402
    PROMPT as SINTEL_PROMPT,
    candidates as sintel_candidates,
    generate,
    select_candidates,
)


def png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    row = b"\x00" + bytes(rgb) * width
    pixels = zlib.compress(row * height, level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


def write_dynamic_archive(
    path: Path,
    *,
    scene: str,
    frame_numbers: tuple[int, ...],
    include_right: bool = True,
) -> None:
    left_png = png_bytes(1280, 720, (20, 40, 60))
    right_png = png_bytes(1280, 720, (60, 40, 20))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for frame_number in reversed(frame_numbers):
            left_root = f"{scene}_left"
            archive.writestr(
                f"{left_root}/images/{left_root}-{frame_number:04d}.png",
                left_png,
            )
            if include_right:
                right_root = f"{scene}_right"
                archive.writestr(
                    f"{right_root}/images/{right_root}-{frame_number:04d}.png",
                    right_png,
                )
        archive.writestr(f"{scene}_left/depths/ignored.geometric.png", left_png)
        archive.writestr("ignored.pkl", b"not an RGB frame")


def make_dynamic_root(root: Path, frame_count: int = 130) -> Path:
    for split in ("train", "valid", "test"):
        archive_root = root / split / "archives"
        archive_root.mkdir(parents=True)
        with zipfile.ZipFile(archive_root / f"{split}_000.zip", "w") as archive:
            archive.writestr(f"frame_annotations_{split}.jgz", b"annotations")
    write_dynamic_archive(
        root / "train" / "archives" / "train_001.zip",
        scene="scene_a",
        frame_numbers=tuple(range(frame_count)),
    )
    return root


def make_sintel_root(root: Path) -> Path:
    left_png = png_bytes(1024, 436, (10, 20, 30))
    right_png = png_bytes(1024, 436, (30, 20, 10))
    for scene_index in range(23):
        scene = f"scene_{scene_index:02d}"
        for render_pass in ("clean", "final"):
            for view, payload in (("left", left_png), ("right", right_png)):
                directory = root / "training" / f"{render_pass}_{view}" / scene
                directory.mkdir(parents=True)
                (directory / "frame_0001.png").write_bytes(payload)
    return root


class Task62FastChecks(unittest.TestCase):
    def test_dynamic_discovery_selection_generation_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            source_root = make_dynamic_root(temporary_path / "source")
            output_root = temporary_path / "output"
            discovered = dynamic_replica_candidates(source_root)

            self.assertEqual(
                [candidate.sample_id for candidate in discovered],
                [
                    "Task_62_video_depth_enhancement_000000046",
                    "Task_62_video_depth_enhancement_000000047",
                ],
            )
            self.assertEqual(discovered[0].frame_numbers, tuple(range(128)))
            self.assertEqual(discovered[1].frame_numbers, (128, 129))
            self.assertEqual(
                select_candidates(
                    discovered,
                    num_samples=None,
                    candidate_indices=[47],
                ),
                [discovered[1]],
            )

            args = SimpleNamespace(
                dataset="dynamic-replica",
                source_root=source_root,
                output_root=output_root,
                num_samples=1,
                candidate_index=[],
                discovery_only=False,
            )
            generate(args)
            generate(args)

            sample = output_root / discovered[0].sample_id
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {
                    "input_video.mp4",
                    "target_video.mp4",
                    "prompt.txt",
                    "metadata.json",
                },
            )
            self.assertEqual(
                (sample / "prompt.txt").read_text(encoding="utf-8"),
                DYNAMIC_REPLICA_PROMPT + "\n",
            )
            self.assertNotIn("10 centimeters", DYNAMIC_REPLICA_PROMPT)
            metadata = json.loads(
                (sample / "metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["source"]["dataset"], "Dynamic Replica")
            self.assertEqual(metadata["source"]["split"], "train")
            self.assertEqual(metadata["optional"]["frame_start"], 0)
            self.assertEqual(metadata["optional"]["frame_end_inclusive"], 127)
            self.assertEqual(metadata["media"]["input"]["num_frames"], 128)
            self.assertEqual(
                metadata["identity"]["sample_fingerprint"],
                sample_fingerprint(metadata),
            )
            metadata["media"]["input"]["fps"] = 24.0
            (sample / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                SampleValidationError,
                "fps disagrees with media",
            ):
                generate(args)

    def test_sintel_behavior_and_nine_digit_identity_remain_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            source_root = make_sintel_root(temporary_path / "source")
            output_root = temporary_path / "output"
            discovered = sintel_candidates(source_root)
            self.assertEqual(len(discovered), 46)
            self.assertEqual(
                discovered[0].sample_id,
                "Task_62_video_depth_enhancement_000000000",
            )
            self.assertEqual(
                discovered[-1].sample_id,
                "Task_62_video_depth_enhancement_000000045",
            )

            generate(
                SimpleNamespace(
                    dataset="sintel",
                    source_root=source_root,
                    output_root=output_root,
                    num_samples=1,
                    candidate_index=[],
                    discovery_only=False,
                )
            )
            sample = output_root / discovered[0].sample_id
            self.assertEqual(
                (sample / "prompt.txt").read_text(encoding="utf-8"),
                SINTEL_PROMPT + "\n",
            )

    def test_dynamic_reader_rejects_unpaired_scene(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source_root = Path(temporary)
            for split in ("train", "valid", "test"):
                archive_root = source_root / split / "archives"
                archive_root.mkdir(parents=True)
                with zipfile.ZipFile(
                    archive_root / f"{split}_000.zip",
                    "w",
                ) as archive:
                    archive.writestr("annotations.jgz", b"annotations")
            write_dynamic_archive(
                source_root / "train" / "archives" / "train_001.zip",
                scene="broken",
                frame_numbers=(0, 1),
                include_right=False,
            )
            with self.assertRaisesRegex(ValueError, "unpaired"):
                dynamic_replica_candidates(source_root)

    def test_dynamic_reader_rejects_non_contiguous_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source_root = Path(temporary)
            for split in ("train", "valid", "test"):
                archive_root = source_root / split / "archives"
                archive_root.mkdir(parents=True)
                with zipfile.ZipFile(
                    archive_root / f"{split}_000.zip",
                    "w",
                ) as archive:
                    archive.writestr("annotations.jgz", b"annotations")
            write_dynamic_archive(
                source_root / "train" / "archives" / "train_001.zip",
                scene="broken",
                frame_numbers=(0, 2),
            )
            with self.assertRaisesRegex(ValueError, "non-contiguous"):
                dynamic_replica_candidates(source_root)

    def test_dynamic_reader_rejects_duplicate_scene_view_across_shards(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source_root = make_dynamic_root(Path(temporary), frame_count=2)
            write_dynamic_archive(
                source_root / "train" / "archives" / "train_002.zip",
                scene="scene_a",
                frame_numbers=(0, 1),
            )
            with self.assertRaisesRegex(ValueError, "duplicate Dynamic Replica"):
                dynamic_replica_candidates(source_root)


if __name__ == "__main__":
    unittest.main()
