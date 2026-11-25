from __future__ import annotations

import configparser
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import compute_sample_fingerprint, validate_metadata  # noqa: E402
from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    BBOX_TO_CROP_SIDE_MULTIPLIER,
    CROP_GUIDE_RGB,
    KNOWN_SOURCE_EXCLUSIONS,
    MAX_TARGET_UPSCALE_FACTOR,
    MIN_CROP_SIDE_FRACTION,
    PROMPT_BYTES,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)
from src.pipeline.source import (  # noqa: E402
    Candidate,
    SequenceRecord,
    assign_candidate_indices,
    candidates_for_sequence,
    discover_sequence_ids,
    load_sequence,
    source_exclusion_reason,
)
from src.pipeline.trajectory import (  # noqa: E402
    Box,
    CropWindow,
    add_crop_guide,
    crop_and_resize,
    derive_crop_trajectory,
    subject_framing_metrics,
    trajectory_sha256,
)


def write_sequence(
    root: Path,
    *,
    split: str,
    sequence_id: str,
    frame_count: int,
    absence_indices: set[int] | None = None,
    move_during_absence: bool = True,
) -> None:
    absence_indices = absence_indices or set()
    sequence_root = root / split / sequence_id
    sequence_root.mkdir(parents=True)
    boxes: list[str] = []
    cover: list[str] = []
    absence: list[str] = []
    cut: list[str] = []
    visible_step = 0
    for index in range(frame_count):
        image = Image.new("RGB", (96, 64), (20, 30, 40))
        draw = ImageDraw.Draw(image)
        is_absent = index in absence_indices
        if move_during_absence:
            x = 10 + min(index, 50)
        else:
            x = 10 + min(visible_step, 50)
        draw.rectangle((x, 20, x + 11, 31), fill=(220, 80, 30))
        image.save(sequence_root / f"{index + 1:08d}.jpg", quality=95)
        boxes.append(f"{x},20,12,12")
        cover.append("0" if is_absent else "8")
        absence.append("1" if is_absent else "0")
        cut.append("0")
        if not is_absent or move_during_absence:
            visible_step += 1
    (sequence_root / "groundtruth.txt").write_text(
        "\n".join(boxes) + "\n", encoding="utf-8"
    )
    (sequence_root / "cover.label").write_text(
        "\n".join(cover) + "\n", encoding="utf-8"
    )
    (sequence_root / "absence.label").write_text(
        "\n".join(absence) + "\n", encoding="utf-8"
    )
    (sequence_root / "cut_by_image.label").write_text(
        "\n".join(cut) + "\n", encoding="utf-8"
    )
    parser = configparser.ConfigParser()
    parser["METAINFO"] = {
        "object_class": "fixture-object",
        "motion_class": "fixture-motion",
    }
    with (sequence_root / "meta_info.ini").open("w", encoding="utf-8") as handle:
        parser.write(handle)


def write_fixture(root: Path) -> None:
    train_id = "GOT-10k_Train_000001"
    val_id = "GOT-10k_Val_000001"
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir(parents=True)
    (root / "train" / "list.txt").write_text(train_id + "\n", encoding="utf-8")
    (root / "val" / "list.txt").write_text(val_id + "\n", encoding="utf-8")
    write_sequence(
        root,
        split="train",
        sequence_id=train_id,
        frame_count=100,
        absence_indices=set(range(30, 35)),
        move_during_absence=False,
    )
    write_sequence(
        root,
        split="val",
        sequence_id=val_id,
        frame_count=39,
    )


class TrajectoryTests(unittest.TestCase):
    def test_absence_freezes_final_window_and_every_window_is_in_bounds(self):
        boxes = tuple(Box(10 + index * 2, 20, 12, 10) for index in range(30))
        absence = tuple(1 if 10 <= index <= 13 else 0 for index in range(30))
        windows = derive_crop_trajectory(
            boxes, absence, frame_width=80, frame_height=60
        )
        self.assertEqual(len(windows), 30)
        for index in range(10, 14):
            self.assertEqual(windows[index], windows[9])
        for window in windows:
            self.assertGreaterEqual(window.left, 0)
            self.assertGreaterEqual(window.top, 0)
            self.assertLessEqual(window.right, 80)
            self.assertLessEqual(window.bottom, 60)
        self.assertEqual(len(trajectory_sha256(windows)), 64)

    def test_present_subject_stays_inside_crop_after_constraint_projection(self):
        boxes = tuple(
            Box(5, 20, 10, 10) if index < 15 else Box(60, 20, 10, 10)
            for index in range(30)
        )
        absence = (0,) * len(boxes)
        windows = derive_crop_trajectory(
            boxes, absence, frame_width=100, frame_height=80
        )
        framing = subject_framing_metrics(
            boxes,
            absence,
            windows,
            frame_width=100,
            frame_height=80,
        )
        self.assertEqual(framing.uncontainable_frames, 0)
        self.assertEqual(framing.subject_outside_crop_frames, 0)
        self.assertLessEqual(framing.max_subject_center_offset_half_side, 1.0)

    def test_bicubic_target_is_square_and_uses_only_in_bounds_box(self):
        image = Image.new("RGB", (80, 60), (10, 20, 30))
        windows = derive_crop_trajectory(
            (Box(0, 0, 12, 12),),
            (0,),
            frame_width=80,
            frame_height=60,
        )
        target = crop_and_resize(image, windows[0])
        self.assertEqual(target.size, (TARGET_WIDTH, TARGET_HEIGHT))

    def test_crop_guide_marks_exact_window_without_entering_target(self):
        image = Image.new("RGB", (80, 60), (10, 20, 30))
        window = CropWindow(center_x=40.0, center_y=30.0, side=30.0)
        guided = add_crop_guide(image, window)
        target = crop_and_resize(image, window)
        self.assertEqual(image.getpixel((25, 15)), (10, 20, 30))
        self.assertEqual(guided.getpixel((25, 15)), CROP_GUIDE_RGB)
        self.assertNotIn(CROP_GUIDE_RGB, set(target.get_flattened_data()))

    def test_loose_crop_limits_upscale_when_source_resolution_allows(self):
        boxes = (Box(300, 200, 20, 20),) * 20
        windows = derive_crop_trajectory(
            boxes,
            (0,) * len(boxes),
            frame_width=1280,
            frame_height=720,
        )
        minimum_side = min(window.side for window in windows)
        self.assertGreaterEqual(
            minimum_side,
            MIN_CROP_SIDE_FRACTION * 720,
        )
        self.assertGreaterEqual(
            minimum_side,
            BBOX_TO_CROP_SIDE_MULTIPLIER * 20,
        )
        self.assertLessEqual(
            TARGET_WIDTH / minimum_side,
            MAX_TARGET_UPSCALE_FACTOR,
        )


class SourceAndPipelineTests(unittest.TestCase):
    def test_known_source_exclusions_are_exact_and_fail_closed(self):
        self.assertEqual(len(KNOWN_SOURCE_EXCLUSIONS), 21)
        for sequence_id, detail in KNOWN_SOURCE_EXCLUSIONS.items():
            self.assertEqual(
                source_exclusion_reason(sequence_id, detail),
                "known-source-exclusion",
            )
            self.assertEqual(
                source_exclusion_reason(sequence_id, detail + " changed"),
                "invalid-source-sequence",
            )
        detail = KNOWN_SOURCE_EXCLUSIONS["GOT-10k_Train_004419"]
        self.assertEqual(
            source_exclusion_reason("GOT-10k_Train_999999", detail),
            "invalid-source-sequence",
        )

    def test_present_bbox_must_intersect_source_canvas(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence_id = "GOT-10k_Train_000001"
            write_sequence(
                root,
                split="train",
                sequence_id=sequence_id,
                frame_count=40,
            )
            groundtruth = root / "train" / sequence_id / "groundtruth.txt"
            rows = groundtruth.read_text(encoding="utf-8").splitlines()
            rows[0] = "100,70,10,10"
            groundtruth.write_text("\n".join(rows) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "present frame 0 bbox does not intersect source frame"
            ):
                load_sequence(root, "train", sequence_id)

    def test_filter_thresholds_are_strict_and_ids_are_zero_based(self):
        root = Path("/fixture")
        boxes = tuple(Box(0, 0, 10, 10) for _ in range(100))

        def sequence(
            sequence_id: str,
            *,
            absence_frames: int,
            oversized_frames: int,
        ) -> SequenceRecord:
            configured_boxes = tuple(
                Box(0, 0, 90, 90) if index < oversized_frames else boxes[index]
                for index in range(100)
            )
            return SequenceRecord(
                split="train",
                sequence_id=sequence_id,
                root=root,
                image_paths=tuple(root / f"{index:08d}.jpg" for index in range(100)),
                boxes=configured_boxes,
                cover=tuple(8 for _ in range(100)),
                absence=tuple(
                    1 if index < absence_frames else 0 for index in range(100)
                ),
                cut_by_image=tuple(0 for _ in range(100)),
                width=100,
                height=100,
                object_class="fixture-object",
                motion_class="fixture-motion",
            )

        accepted, exclusions = candidates_for_sequence(
            sequence(
                "GOT-10k_Train_000002",
                absence_frames=20,
                oversized_frames=50,
            )
        )
        self.assertEqual(len(accepted), 1)
        self.assertEqual(exclusions, [])
        self.assertGreater(accepted[0].minimum_side_clamp_frames, 0)
        self.assertGreater(accepted[0].maximum_side_clamp_frames, 0)
        self.assertEqual(accepted[0].longest_absence_run_frames, 20)
        self.assertEqual(accepted[0].crop_side_ratio, 1.0)
        rejected_absence, absence_exclusions = candidates_for_sequence(
            sequence(
                "GOT-10k_Train_000003",
                absence_frames=21,
                oversized_frames=0,
            )
        )
        self.assertEqual(rejected_absence, [])
        self.assertEqual(
            [item.reason for item in absence_exclusions],
            ["absence-ratio-above-limit"],
        )
        rejected_size, size_exclusions = candidates_for_sequence(
            sequence(
                "GOT-10k_Train_000004",
                absence_frames=0,
                oversized_frames=51,
            )
        )
        self.assertEqual(rejected_size, [])
        self.assertEqual(
            [item.reason for item in size_exclusions],
            ["oversized-object-ratio-above-limit"],
        )

        later = accepted[0]
        earlier = Candidate(
            **{
                **later.__dict__,
                "sequence_id": "GOT-10k_Train_000001",
                "window_start": 0,
                "window_end": 100,
            }
        )
        ordered = assign_candidate_indices((later, earlier))
        self.assertEqual(
            [item.sequence_id for item in ordered],
            [earlier.sequence_id, later.sequence_id],
        )
        self.assertEqual(
            ordered[0].sample_id, "Task_195_subject_auto_reframe_000000000"
        )

    def test_uncontainable_subject_and_camera_jump_are_excluded(self):
        root = Path("/fixture")

        def sequence(
            sequence_id: str,
            boxes: tuple[Box, ...],
            *,
            width: int,
            height: int,
        ) -> SequenceRecord:
            return SequenceRecord(
                split="train",
                sequence_id=sequence_id,
                root=root,
                image_paths=tuple(
                    root / f"{index:08d}.jpg" for index in range(len(boxes))
                ),
                boxes=boxes,
                cover=tuple(8 for _ in boxes),
                absence=tuple(0 for _ in boxes),
                cut_by_image=tuple(0 for _ in boxes),
                width=width,
                height=height,
                object_class="fixture-object",
                motion_class="fixture-motion",
            )

        uncontainable, uncontainable_exclusions = candidates_for_sequence(
            sequence(
                "GOT-10k_Train_000005",
                (Box(0, 10, 70, 10),) + (Box(0, 10, 10, 10),) * 99,
                width=100,
                height=60,
            )
        )
        self.assertEqual(uncontainable, [])
        self.assertEqual(
            [item.reason for item in uncontainable_exclusions],
            ["uncontainable-subject-frame"],
        )

        jumping, jumping_exclusions = candidates_for_sequence(
            sequence(
                "GOT-10k_Train_000006",
                (Box(50, 200, 40, 40),) * 50 + (Box(1150, 200, 40, 40),) * 50,
                width=1280,
                height=720,
            )
        )
        self.assertEqual(jumping, [])
        self.assertEqual(
            [item.reason for item in jumping_exclusions],
            ["camera-motion-above-limit"],
        )

    def test_source_inventory_filter_order_and_integration_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "GOT-10k"
            output = root / "output"
            write_fixture(raw)
            self.assertEqual(
                discover_sequence_ids(raw, allow_fixture_source=True),
                (
                    ("train", "GOT-10k_Train_000001"),
                    ("val", "GOT-10k_Val_000001"),
                ),
            )
            sequence = load_sequence(raw, "train", "GOT-10k_Train_000001")
            candidates, exclusions = candidates_for_sequence(sequence)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(exclusions, [])

            pipeline = TaskPipeline(
                PipelineConfig(
                    raw_root=raw,
                    output_root=output,
                    repository_root=REPOSITORY_ROOT,
                    allow_fixture_source=True,
                )
            )
            all_candidates, all_exclusions = pipeline.inventory()
            self.assertEqual(len(all_candidates), 1)
            self.assertEqual(
                [item.reason for item in all_exclusions], ["short-tail-window"]
            )
            selected = pipeline.select(all_candidates, num_samples=1)
            first = pipeline.generate(selected)
            self.assertEqual(first[0]["status"], "generated")
            second = pipeline.generate(selected)
            self.assertEqual(second[0]["status"], "skipped-valid-existing")
            sample = output / selected[0].sample_id
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {
                    "input_video.mp4",
                    "target_video.mp4",
                    "prompt.txt",
                    "metadata.json",
                },
            )
            self.assertEqual((sample / "prompt.txt").read_bytes(), PROMPT_BYTES)
            metadata = json.loads(
                (sample / "metadata.json").read_text(encoding="utf-8")
            )
            validate_metadata(
                metadata,
                sample_id=selected[0].sample_id,
                expected_commit=pipeline.generation_commit,
                require_1_2=True,
            )
            self.assertEqual(
                metadata["identity"]["sample_fingerprint"],
                compute_sample_fingerprint(metadata),
            )
            self.assertEqual(metadata["media"]["input"]["width"], 96)
            self.assertEqual(metadata["media"]["target"]["width"], 512)
            self.assertEqual(metadata["optional"]["absence_frames"], 5)
            self.assertEqual(
                metadata["optional"]["crop"]["risk_metrics"][
                    "longest_absence_run_frames"
                ],
                5,
            )
            self.assertEqual(
                first[0]["audit"]["framing_audit"]["subject_outside_crop_frames"],
                0,
            )
            self.assertIn(
                "input_expected_crop_guide_max_abs_rgb_error",
                first[0]["audit"]["pixel_audit"],
            )

            changed_commit = copy.deepcopy(metadata)
            changed_commit["pipeline"]["commit"] = "f" * 40
            self.assertEqual(
                compute_sample_fingerprint(metadata),
                compute_sample_fingerprint(changed_commit),
            )
            changed_source = copy.deepcopy(metadata)
            changed_source["source"]["sample_id"] = "GOT-10k_Train_999999"
            self.assertNotEqual(
                compute_sample_fingerprint(metadata),
                compute_sample_fingerprint(changed_source),
            )

            second_output = root / "output-two"
            second_pipeline = TaskPipeline(
                PipelineConfig(
                    raw_root=raw,
                    output_root=second_output,
                    repository_root=REPOSITORY_ROOT,
                    allow_fixture_source=True,
                )
            )
            second_candidates, _ = second_pipeline.inventory()
            second_pipeline.generate(
                second_pipeline.select(second_candidates, num_samples=1)
            )
            for filename in (
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
            ):
                first_digest = hashlib.sha256((sample / filename).read_bytes()).digest()
                second_digest = hashlib.sha256(
                    (second_output / selected[0].sample_id / filename).read_bytes()
                ).digest()
                self.assertEqual(first_digest, second_digest)

            (sample / "unexpected.txt").write_text("collision", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exact four-file set"):
                pipeline.generate(selected)

    def test_first_n_does_not_advance_after_existing_output(self):
        candidates = tuple(
            type("Fixture", (), {"index": index})() for index in range(3)
        )
        selected = TaskPipeline.select(candidates, num_samples=2)  # type: ignore[arg-type]
        self.assertEqual([item.index for item in selected], [0, 1])


if __name__ == "__main__":
    unittest.main()
