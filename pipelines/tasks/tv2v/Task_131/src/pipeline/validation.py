from __future__ import annotations

import json
import math
from pathlib import Path

from core import validate_sample

from .config import (
    CAMERA_KEY,
    INPUT_OUTPUT_FRAMES,
    INPUT_SOURCE_FRAMES,
    HANGING_MUG_POST_RELEASE_CONTEXT_SOURCE_FRAMES,
    LIFT_POT_VISIBLE_CONTEXT_SOURCE_FRAMES,
    MAXIMUM_TARGET_OUTPUT_FRAMES,
    MINIMUM_TARGET_OUTPUT_FRAMES,
    MINIMUM_VISIBLE_CONTEXT_SOURCE_FRAMES,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_VERSION,
    RAW_BUCKET,
    RAW_ROOT,
    SOURCE_FPS,
    TASK_ID,
    TASK_NAME,
)
from .models import ArmPhaseLandmarks
from .prompting import build_prompt


def _close(left: float, right: float, tolerance: float = 1e-8) -> bool:
    return math.isclose(left, right, abs_tol=tolerance, rel_tol=0.0)


def validate_task_sample(sample_dir: Path) -> None:
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    metadata = json.loads(
        (sample_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata["task"] != {
        "id": TASK_ID,
        "name": TASK_NAME,
        "modality": "v2v",
    }:
        raise ValueError("Task 131 identity mismatch")
    if metadata["pipeline"] != {
        "name": TASK_NAME,
        "version": PIPELINE_VERSION,
    }:
        raise ValueError("Task 131 pipeline identity mismatch")
    source = metadata["source"]
    expected_source_prefix = f"s3://{RAW_BUCKET}/{RAW_ROOT}/"
    if not source["uri"].startswith(expected_source_prefix):
        raise ValueError("Task 131 source URI is outside pinned Raw")

    optional = metadata["optional"]
    if list(optional) != [
        "source_instruction",
        "prompt",
        "prompt_policy",
        "source_episode",
        "source_window",
        "action_landmarks",
        "visual_audit",
    ]:
        raise ValueError("Task 131 optional metadata order/content mismatch")
    if {"decision", "stratum", "reason"} & set(optional):
        raise ValueError("Gate review facts must not enter sample metadata")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    robotwin_task = optional["source_episode"]["robotwin_task"]
    arm_phases = optional["action_landmarks"]["arm_phases"]
    expected_prompt = build_prompt(
        optional["source_instruction"],
        robotwin_task,
        ArmPhaseLandmarks(**arm_phases),
    )
    if (
        prompt != optional["prompt"]
        or prompt != expected_prompt.prompt
        or optional["prompt_policy"] != expected_prompt.policy
    ):
        raise ValueError("Task 131 prompt policy/source mismatch")

    episode = optional["source_episode"]
    if list(episode) != [
        "episode_index",
        "episode_length_frames",
        "task_index",
        "robotwin_task",
    ]:
        raise ValueError("Task 131 source episode metadata mismatch")
    expected_source_id = f"episode_{int(episode['episode_index']):06d}"
    if source["sample_id"] != expected_source_id:
        raise ValueError("Task 131 source sample ID mismatch")

    window = optional["source_window"]
    if list(window) != [
        "camera",
        "source_video_file_index",
        "source_episode_from_timestamp",
        "source_episode_to_timestamp",
        "input",
        "target",
    ]:
        raise ValueError("Task 131 source window metadata mismatch")
    if window["camera"] != CAMERA_KEY:
        raise ValueError("Task 131 camera mismatch")
    expected_window_keys = [
        "frame_start_inclusive",
        "frame_end_exclusive",
        "time_start",
        "time_end",
    ]
    input_window = window["input"]
    target_window = window["target"]
    if list(input_window) != expected_window_keys or list(
        target_window
    ) != expected_window_keys:
        raise ValueError("Task 131 input/target window metadata mismatch")
    if (
        input_window["frame_end_exclusive"]
        - input_window["frame_start_inclusive"]
        != INPUT_SOURCE_FRAMES
    ):
        raise ValueError("Task 131 input must contain 30 source frames")
    if (
        input_window["frame_end_exclusive"]
        != target_window["frame_start_inclusive"]
        or not _close(input_window["time_end"], target_window["time_start"])
    ):
        raise ValueError("Task 131 source windows are not contiguous")
    if target_window["frame_end_exclusive"] != episode["episode_length_frames"]:
        raise ValueError("Task 131 target does not end at episode end")
    episode_start = float(window["source_episode_from_timestamp"])
    for source_window in (input_window, target_window):
        expected_start = (
            episode_start
            + int(source_window["frame_start_inclusive"]) / SOURCE_FPS
        )
        expected_end = (
            episode_start
            + int(source_window["frame_end_exclusive"]) / SOURCE_FPS
        )
        if not _close(float(source_window["time_start"]), expected_start):
            raise ValueError("Task 131 source window start time mismatch")
        if not _close(float(source_window["time_end"]), expected_end):
            raise ValueError("Task 131 source window end time mismatch")

    landmarks = optional["action_landmarks"]
    if list(landmarks) != [
        "active_arm",
        "motion_onset_frame",
        "visual_motion_onset_frame",
        "split_source_frame",
        "gripper_close_frame",
        "gripper_dimension",
        "visible_context_frames",
        "visual_motion_peak_ratio",
        "arm_phases",
    ]:
        raise ValueError("Task 131 action landmark metadata mismatch")
    if landmarks["active_arm"] not in {"left", "right", "both"}:
        raise ValueError("Task 131 active arm mismatch")
    if landmarks["split_source_frame"] != input_window["frame_end_exclusive"]:
        raise ValueError("Task 131 split/window mismatch")
    minimum_visible_context = (
        LIFT_POT_VISIBLE_CONTEXT_SOURCE_FRAMES
        if robotwin_task == "lift_pot"
        else MINIMUM_VISIBLE_CONTEXT_SOURCE_FRAMES
    )
    if (
        landmarks["split_source_frame"]
        - landmarks["visual_motion_onset_frame"]
        < minimum_visible_context
    ):
        raise ValueError("Task 131 input lacks visible motion context")
    if not (
        landmarks["motion_onset_frame"]
        < landmarks["split_source_frame"]
        and landmarks["visual_motion_onset_frame"]
        < landmarks["split_source_frame"]
    ):
        raise ValueError("Task 131 landmark order mismatch")
    if landmarks["visible_context_frames"] != (
        landmarks["split_source_frame"]
        - landmarks["visual_motion_onset_frame"]
    ):
        raise ValueError("Task 131 visible context mismatch")
    if landmarks["visual_motion_peak_ratio"] <= 0:
        raise ValueError("Task 131 visual motion evidence mismatch")
    if list(arm_phases) != [
        "left_close_frame",
        "left_release_frame",
        "right_close_frame",
        "right_release_frame",
        "first_close_arm",
        "first_release_arm",
    ]:
        raise ValueError("Task 131 arm phase landmark mismatch")
    for key in (
        "left_close_frame",
        "left_release_frame",
        "right_close_frame",
        "right_release_frame",
    ):
        frame = arm_phases[key]
        if frame is not None and not 0 <= int(frame) < episode["episode_length_frames"]:
            raise ValueError("Task 131 arm phase frame is out of range")
    if arm_phases["first_close_arm"] not in {None, "left", "right", "both"}:
        raise ValueError("Task 131 first close arm mismatch")
    if arm_phases["first_release_arm"] not in {None, "left", "right", "both"}:
        raise ValueError("Task 131 first release arm mismatch")
    if robotwin_task == "hanging_mug":
        left_release = arm_phases["left_release_frame"]
        if (
            left_release is None
            or landmarks["split_source_frame"]
            < left_release + HANGING_MUG_POST_RELEASE_CONTEXT_SOURCE_FRAMES
        ):
            raise ValueError("Task 131 hanging-mug phase split mismatch")
    visual_audit = optional["visual_audit"]
    if visual_audit["decoded_frame_count"] != episode["episode_length_frames"]:
        raise ValueError("Task 131 visual audit frame count mismatch")
    if (
        visual_audit["first_sustained_side_motion_frame"]
        != landmarks["visual_motion_onset_frame"]
    ):
        raise ValueError("Task 131 visual audit onset mismatch")

    input_media = metadata["media"]["input"]
    target_media = metadata["media"]["target"]
    if input_media != {
        "file": "input_video.mp4",
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "fps": float(OUTPUT_FPS),
        "num_frames": INPUT_OUTPUT_FRAMES,
    }:
        raise ValueError("Task 131 input media contract mismatch")
    if (
        target_media["file"] != "target_video.mp4"
        or target_media["width"] != OUTPUT_WIDTH
        or target_media["height"] != OUTPUT_HEIGHT
        or not _close(float(target_media["fps"]), float(OUTPUT_FPS), 0.01)
        or not MINIMUM_TARGET_OUTPUT_FRAMES
        <= int(target_media["num_frames"])
        <= MAXIMUM_TARGET_OUTPUT_FRAMES
    ):
        raise ValueError("Task 131 target media contract mismatch")
