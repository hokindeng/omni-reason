from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import (  # noqa: E402
    load_frame_labels,
    normalize_behavior,
)
from src.pipeline.candidates import (  # noqa: E402
    Candidate,
    discover_recordings,
    load_candidate_inventory,
    load_raw_inventory,
    qualify_candidates,
)
from src.pipeline.config import PipelineConfig  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    _load_archive_binding,
    audit_sample,
    generate_sample,
)
from src.pipeline.seq import HEADER_FORMAT, SeqReader  # noqa: E402

COMMIT = "a" * 40


def _jpeg_frame(width: int, height: int, index: int) -> bytes:
    image = Image.new("L", (width, height), color=35 + index * 25)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def write_seq(path: Path, width: int, height: int, frames: int, fps: float) -> None:
    header = struct.pack(
        HEADER_FORMAT,
        0xFEED,
        b"Synthetic MARS".ljust(24, b"\0"),
        3,
        1024,
        b"Task 380 test".ljust(512, b"\0"),
        width,
        height,
        8,
        8,
        width * height,
        102,
        frames,
        0,
        width * height + 16,
        fps,
        0,
        b"".ljust(428, b"\0"),
    )
    with path.open("wb") as handle:
        handle.write(header)
        for index in range(frames):
            jpeg = _jpeg_frame(width, height, index)
            handle.write(struct.pack("<I", len(jpeg) + 4))
            handle.write(jpeg)
            handle.write(b"\0" * 16)


def write_annotation(path: Path, frames: int, fps: int) -> None:
    path.write_text(
        "\n".join(
            [
                "Bento annotation file",
                "Movie file(s):",
                "",
                "Stimulus name:",
                "Annotation start frame: 1",
                f"Annotation stop frame: {frames}",
                f"Annotation framerate: {fps}",
                "",
                "List of channels:",
                "Ch1",
                "",
                "List of annotations:",
                "attack",
                "investigation",
                "mount",
                "",
                "Ch1----------",
                ">attack",
                "Start Stop Duration",
                "1 1 1",
                "",
                ">investigation",
                "Start Stop Duration",
                "2 2 1",
                "",
                ">mount",
                "Start Stop Duration",
                "3 3 1",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_pose(path: Path, width: int, height: int, frames: int) -> None:
    keypoints, scores, bscores, bbox = [], [], [], []
    for frame in range(frames):
        mice = []
        for mouse in range(2):
            base_x = 12 + mouse * 28 + frame
            xs = [
                base_x,
                base_x - 2,
                base_x + 2,
                base_x,
                base_x - 3,
                base_x + 3,
                base_x,
            ]
            ys = [12, 15, 15, 20, 28, 28, 35]
            mice.append([xs, ys])
        keypoints.append(mice)
        scores.append([[0.95] * 7, [0.95] * 7])
        bscores.append([0.99, 0.99])
        bbox.append([[0.05, 0.1, 0.45, 0.9], [0.5, 0.1, 0.95, 0.9]])
    path.write_text(
        json.dumps(
            {"keypoints": keypoints, "scores": scores, "bscores": bscores, "bbox": bbox}
        ),
        encoding="utf-8",
    )


class Task380PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="task380-test-")
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        self.recording = self.raw / "train" / "MouseSynthetic_000001"
        self.recording.mkdir(parents=True)
        for split in ("validation", "test_1", "test_2"):
            (self.raw / split).mkdir(parents=True)
        self.width, self.height, self.frames, self.fps = 64, 48, 4, 4
        self.seq = self.recording / "MouseSynthetic_Top.seq"
        self.pose = self.recording / "MouseSynthetic_pose_top_v1_8.json"
        self.annotation = self.recording / "MouseSynthetic_Top.annot"
        write_seq(self.seq, self.width, self.height, self.frames, self.fps)
        write_pose(self.pose, self.width, self.height, self.frames)
        write_annotation(self.annotation, self.frames, self.fps)
        self.config = PipelineConfig(
            width=self.width,
            height=self.height,
            output_fps=self.fps,
            window_frames=self.frames,
            stride_frames=self.frames,
            line_width=2,
            point_radius=2,
        )
        self.candidate = Candidate(
            index=0,
            split="train",
            recording_id=self.recording.name,
            recording_key=f"train/{self.recording.name}",
            start_frame=0,
            stop_frame=self.frames,
            seq_relative_path=self.seq.relative_to(self.raw).as_posix(),
            pose_relative_path=self.pose.relative_to(self.raw).as_posix(),
            annotation_relative_path=self.annotation.relative_to(self.raw).as_posix(),
            pose_version="1_8",
            source_seq_frames=self.frames,
            source_annotation_frames=self.frames,
            source_header_fps=float(self.fps),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_official_compatible_label_mapping(self) -> None:
        self.assertEqual(normalize_behavior("intruder_attacks"), "attack")
        self.assertEqual(normalize_behavior("close investigation"), "investigation")
        self.assertEqual(normalize_behavior("aggressivemount"), "mount")
        self.assertEqual(normalize_behavior("bite"), "other")
        self.assertEqual(
            load_frame_labels(self.annotation, self.frames),
            ["attack", "investigation", "mount", "other"],
        )

    def test_seq_reader_detects_timestamp_and_decodes(self) -> None:
        with SeqReader(self.seq) as reader:
            self.assertEqual(reader.header.timestamp_bytes, 16)
            self.assertEqual(reader.header.allocated_frames, self.frames)
            self.assertEqual(reader.read_frame(2).size, (self.width, self.height))

    def test_end_to_end_resume_and_reproduction(self) -> None:
        first = self.root / "first"
        second = self.root / "second"
        result = generate_sample(
            self.candidate,
            raw_root=self.raw,
            output_root=first,
            expected_commit=COMMIT,
            config=self.config,
        )
        self.assertEqual(result["status"], "generated")
        sample = first / self.candidate.sample_id(self.config)
        self.assertEqual(
            sorted(path.name for path in sample.iterdir()),
            [
                "input_video.mp4",
                "metadata.json",
                "prompt.txt",
                "target_video.mp4",
            ],
        )
        self.assertEqual(
            generate_sample(
                self.candidate,
                raw_root=self.raw,
                output_root=first,
                expected_commit=COMMIT,
                config=self.config,
            )["status"],
            "verified-existing",
        )
        generate_sample(
            self.candidate,
            raw_root=self.raw,
            output_root=second,
            expected_commit=COMMIT,
            config=self.config,
        )
        reproduced = second / self.candidate.sample_id(self.config)
        for name in (
            "input_video.mp4",
            "target_video.mp4",
            "prompt.txt",
            "metadata.json",
        ):
            self.assertEqual(
                hashlib.sha256((sample / name).read_bytes()).hexdigest(),
                hashlib.sha256((reproduced / name).read_bytes()).hexdigest(),
            )
        self.assertEqual(
            audit_sample(sample, expected_commit=COMMIT, config=self.config)["status"],
            "valid",
        )

    def test_pose_qc_fails_closed(self) -> None:
        payload = json.loads(self.pose.read_text(encoding="utf-8"))
        for frame_scores in payload["scores"]:
            frame_scores[0] = [0.0] * 7
        self.pose.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid-frame threshold"):
            generate_sample(
                self.candidate,
                raw_root=self.raw,
                output_root=self.root / "bad",
                expected_commit=COMMIT,
                config=self.config,
            )

    def test_candidate_inventory_reindexes_and_binds_digest(self) -> None:
        eligible, inventory = qualify_candidates(
            [self.candidate],
            self.raw,
            raw_inventory_sha256="b" * 64,
            config=self.config,
            enforce_minimum=False,
        )
        self.assertEqual([candidate.index for candidate in eligible], [0])
        path = self.root / "candidates.json"
        path.write_text(json.dumps(inventory), encoding="utf-8")
        loaded, payload = load_candidate_inventory(
            path,
            expected_raw_inventory_sha256="b" * 64,
            config=self.config,
            enforce_minimum=False,
        )
        self.assertEqual(loaded, eligible)
        self.assertEqual(payload["eligible_candidate_count"], 1)

    def test_raw_inventory_round_trip_reconstructs_candidates(self) -> None:
        candidates, inventory = discover_recordings(
            self.raw,
            config=self.config,
            enforce_counts=False,
        )
        path = self.root / "raw-inventory.json"
        path.write_text(json.dumps(inventory), encoding="utf-8")
        loaded, payload = load_raw_inventory(
            path,
            config=self.config,
            enforce_counts=False,
        )
        self.assertEqual(loaded, candidates)
        self.assertEqual(payload["inventory_sha256"], inventory["inventory_sha256"])

    def test_pose_allows_only_empty_publisher_crop_placeholder(self) -> None:
        payload = json.loads(self.pose.read_text(encoding="utf-8"))
        payload["crop_bounds"] = []
        self.pose.write_text(json.dumps(payload), encoding="utf-8")
        generate_sample(
            self.candidate,
            raw_root=self.raw,
            output_root=self.root / "empty-crop",
            expected_commit=COMMIT,
            config=self.config,
        )
        payload["crop_bounds"] = [[0, 0, self.width, self.height]]
        self.pose.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "crop_bounds"):
            generate_sample(
                self.candidate,
                raw_root=self.raw,
                output_root=self.root / "nonempty-crop",
                expected_commit=COMMIT,
                config=self.config,
            )

    def test_frozen_s3_inventory_binds_all_four_archives(self) -> None:
        inventory = TASK_ROOT / "raw_s3_inventory.json"
        for split in ("train", "validation", "test_1", "test_2"):
            binding = _load_archive_binding(inventory, split, PipelineConfig())
            self.assertIsNotNone(binding)
            self.assertEqual(binding["split"], split)
            self.assertTrue(binding["version_id"])

    def test_gate_b_selection_is_frozen_and_covers_required_strata(self) -> None:
        selection = json.loads(
            (TASK_ROOT / "gate_b_selection.json").read_text(encoding="utf-8")
        )
        samples = selection["samples"]
        self.assertEqual(selection["schema_version"], "task-380-gate-b-selection/1")
        self.assertEqual(selection["eligible_candidate_count"], 5679)
        self.assertEqual(len(samples), 8)
        self.assertEqual(
            [sample["index"] for sample in samples],
            [96, 1387, 3644, 4215, 4407, 4865, 5166, 5497],
        )
        self.assertEqual(len({sample["sample_id"] for sample in samples}), 8)
        split_counts = {
            split: sum(sample["split"] == split for sample in samples)
            for split in ("train", "validation", "test_1", "test_2")
        }
        self.assertEqual(split_counts, selection["coverage"]["splits"])
        self.assertEqual({sample["pose_version"] for sample in samples}, {"1_7", "1_8"})
        self.assertEqual(
            {
                label
                for sample in samples
                for label, count in sample["label_counts"].items()
                if count
            },
            {"attack", "investigation", "mount", "other"},
        )
        self.assertTrue(
            any(sample["label_transition_count"] >= 15 for sample in samples)
        )
        self.assertLess(min(sample["median_nose_distance"] for sample in samples), 20)
        self.assertGreater(
            max(sample["median_nose_distance"] for sample in samples), 800
        )
        self.assertLess(min(sample["valid_point_fraction"] for sample in samples), 0.93)
        self.assertTrue(all(1 <= len(sample["review_cues"]) <= 3 for sample in samples))


if __name__ == "__main__":
    unittest.main()
