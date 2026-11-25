from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from core.base import validate_sample_directory
from src.pipeline.config import PROMPT, REFERENCE_PATH, TASK_ID, TASK_NAME
from src.pipeline.media import build_expected_frames, read_video
from src.pipeline.pipeline import generate_sample
from src.pipeline.s3_output import BUCKET, _expected_local_files, derive_output_prefix
from src.pipeline.source import (
    Candidate,
    SourceLayout,
    first_goal_position_settled_frame,
)


COMMIT = "a" * 40


def synthetic_frames(count: int = 70, size: int = 64) -> np.ndarray:
    frames = np.zeros((count, size, size, 3), dtype=np.uint8)
    x = np.arange(size, dtype=np.uint8)[None, :]
    y = np.arange(size, dtype=np.uint8)[:, None]
    for index in range(count):
        frames[index, :, :, 0] = (index * 3) % 256
        frames[index, :, :, 1] = (x + index) % 256
        frames[index, :, :, 2] = (y + index * 2) % 256
    return frames


def synthetic_layout(size: int = 64) -> SourceLayout:
    return SourceLayout(
        pixels_path="pixels",
        position_path="position",
        yaw_path="yaw",
        quaternion_path=None,
        success_path="success",
        target_block_path="target_block",
        target_position_path="target_position",
        target_yaw_path="target_yaw",
        episode_lengths_path="ep_len",
        episode_offsets_path="ep_offset",
        episode_indices_path="ep_idx",
        step_indices_path="step_idx",
        episode_ids_path="id",
        total_steps=70,
        episode_count=1,
        pixel_height=size,
        pixel_width=size,
    )


def synthetic_candidate() -> Candidate:
    return Candidate(
        ordinal=0,
        sample_id=f"{TASK_ID}_{TASK_NAME}_000000000",
        episode_index=0,
        episode_id=123,
        episode_offset=0,
        episode_length=70,
        input_start=0,
        boundary=40,
        target_end=60,
        goal_frame=59,
        boundary_position=(0.0, 0.0, 0.0),
        goal_position=(0.1, 0.2, 0.0),
        boundary_yaw=0.0,
        goal_yaw=0.5,
        translation_metres=0.22360679775,
        yaw_radians=0.5,
        stable_translation_metres=0.001,
        stable_yaw_radians=0.01,
        simulator_target_position=(0.1, 0.2, 0.0),
        simulator_target_yaw=0.5,
        goal_target_translation_error_metres=0.0,
        goal_target_yaw_error_radians=0.0,
        goal_position_first_settled_frame=57,
        goal_position_settled_lead_frames=2,
        motion_stratum="short__moderate_translation__moderate_yaw",
    )


class Task455RV2VTests(unittest.TestCase):
    def test_frame_split_uses_left_history_and_one_exact_goal(self) -> None:
        frames = synthetic_frames()
        input_frames, target_frames, goal = build_expected_frames(
            frames,
            offset=0,
            boundary=40,
            goal_frame=59,
            target_end=60,
        )
        self.assertEqual(input_frames.shape, (40, 64, 64, 3))
        self.assertTrue(np.array_equal(input_frames, frames[:40]))
        self.assertTrue(np.array_equal(target_frames, frames[40:60]))
        self.assertTrue(np.array_equal(goal, frames[59]))

    def test_generation_is_canonical_and_resumable(self) -> None:
        frames = synthetic_frames()
        candidate = synthetic_candidate()
        layout = synthetic_layout()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "source.h5"
            output_root = root / "output"
            with h5py.File(source_path, "w") as handle:
                handle.create_dataset("pixels", data=frames)
                destination, resumed = generate_sample(
                    handle,
                    layout,
                    candidate,
                    output_root=output_root,
                    commit=COMMIT,
                )
                self.assertFalse(resumed)
                self.assertEqual(
                    {item.name for item in destination.iterdir()},
                    {
                        "input_video.mp4",
                        "target_video.mp4",
                        "prompt.txt",
                        "metadata.json",
                        "reference",
                    },
                )
                reference_path = destination / REFERENCE_PATH
                with Image.open(reference_path) as reference:
                    self.assertEqual(reference.format, "PNG")
                    self.assertTrue(np.array_equal(np.asarray(reference), frames[59]))
                input_info, decoded_input = read_video(destination / "input_video.mp4")
                target_info, decoded_target = read_video(destination / "target_video.mp4")
                self.assertEqual((input_info.width, input_info.height), (64, 64))
                self.assertEqual((target_info.width, target_info.height), (64, 64))
                self.assertEqual(len(decoded_input), 40)
                self.assertEqual(len(decoded_target), 20)
                self.assertEqual(
                    (destination / "prompt.txt").read_text(encoding="utf-8"),
                    PROMPT + "\n",
                )
                metadata = json.loads(
                    (destination / "metadata.json").read_text(encoding="utf-8")
                )
                self.assertEqual(metadata["schema_version"], "1.0")
                self.assertEqual(metadata["task"]["modality"], "rv2v")
                self.assertEqual(
                    [asset["path"] for asset in metadata["reference"]["assets"]],
                    [REFERENCE_PATH],
                )
                self.assertEqual(
                    validate_sample_directory(destination, expected_commit=COMMIT)[
                        "payload_object_count"
                    ],
                    5,
                )
                publishable = _expected_local_files(
                    output_root, expected_commit=COMMIT
                )
                self.assertEqual(
                    [relative for relative, _ in publishable],
                    [
                        f"{candidate.sample_id}/input_video.mp4",
                        f"{candidate.sample_id}/target_video.mp4",
                        f"{candidate.sample_id}/prompt.txt",
                        f"{candidate.sample_id}/metadata.json",
                        f"{candidate.sample_id}/{REFERENCE_PATH}",
                    ],
                )
                resumed_path, resumed = generate_sample(
                    handle,
                    layout,
                    candidate,
                    output_root=output_root,
                    commit=COMMIT,
                )
                self.assertTrue(resumed)
                self.assertEqual(resumed_path, destination)

    def test_reference_tamper_fails_closed(self) -> None:
        frames = synthetic_frames()
        candidate = synthetic_candidate()
        layout = synthetic_layout()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with h5py.File(root / "source.h5", "w") as handle:
                handle.create_dataset("pixels", data=frames)
                destination, _ = generate_sample(
                    handle,
                    layout,
                    candidate,
                    output_root=root / "output",
                    commit=COMMIT,
                )
                reference_path = destination / REFERENCE_PATH
                changed = frames[59].copy()
                changed[0, 0, 0] ^= 1
                Image.fromarray(changed).save(reference_path, format="PNG")
                with self.assertRaisesRegex(ValueError, "Reference image differs"):
                    generate_sample(
                        handle,
                        layout,
                        candidate,
                        output_root=root / "output",
                        commit=COMMIT,
                    )

    def test_position_settling_finds_first_five_frame_visit(self) -> None:
        positions = np.ones((20, 3), dtype=np.float64)
        positions[:7] = 0.0
        self.assertEqual(
            first_goal_position_settled_frame(
                positions,
                np.ones(3),
                start=0,
                goal=19,
            ),
            11,
        )

    def test_publication_namespace_is_rv2v(self) -> None:
        run_id = "b" * 64
        self.assertEqual(BUCKET, "__OMNI_RV2V_BUCKET__")
        self.assertEqual(
            derive_output_prefix(scope="validation", generation_run_id=run_id),
            f"validation/{TASK_ID}_{TASK_NAME}/runs/{run_id}/gate-b/",
        )


if __name__ == "__main__":
    unittest.main()
