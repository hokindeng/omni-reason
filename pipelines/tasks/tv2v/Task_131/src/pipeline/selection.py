from __future__ import annotations

import math

from .config import (
    GRIPPER_CLOSE_THRESHOLD,
    GRIPPER_RELEASE_THRESHOLD,
    HANGING_MUG_POST_RELEASE_CONTEXT_SOURCE_FRAMES,
    INPUT_SOURCE_FRAMES,
    LIFT_POT_VISIBLE_CONTEXT_SOURCE_FRAMES,
    MAXIMUM_TARGET_OUTPUT_FRAMES,
    MINIMUM_TARGET_OUTPUT_FRAMES,
    MINIMUM_VISIBLE_CONTEXT_SOURCE_FRAMES,
    MOTION_THRESHOLD,
    OUTPUT_FPS,
    SOURCE_FPS,
)
from .models import ArmPhaseLandmarks, SplitLandmarks
from .prompting import normalize_instruction


def prompt_for(instruction: str) -> str:
    normalized = normalize_instruction(instruction).rstrip(".")
    return f"Continue the observed robot manipulation: {normalized}."


def screen_instruction(instruction: str) -> str | None:
    normalized = normalize_instruction(instruction)
    if not normalized:
        return "empty_instruction"
    return None


def _first_sustained_motion(
    actions: list[list[float]],
    joint_indices: tuple[int, ...],
) -> int:
    initial = actions[0]
    moving = []
    for action in actions:
        delta = max(abs(action[index] - initial[index]) for index in joint_indices)
        moving.append(delta >= MOTION_THRESHOLD)
    for index in range(max(0, len(moving) - 2)):
        if all(moving[index : index + 3]):
            return index
    raise ValueError("no_sustained_motion")


def _first_gripper_close(
    actions: list[list[float]],
    gripper_index: int,
) -> int | None:
    initial = actions[0][gripper_index]
    threshold = initial - GRIPPER_CLOSE_THRESHOLD
    for index, action in enumerate(actions):
        if action[gripper_index] <= threshold:
            return index
    return None


def _first_gripper_release(
    actions: list[list[float]],
    gripper_index: int,
    close_frame: int | None,
) -> int | None:
    if close_frame is None:
        return None
    initial = actions[0][gripper_index]
    threshold = initial - GRIPPER_RELEASE_THRESHOLD
    for index in range(close_frame + 3, len(actions)):
        if actions[index][gripper_index] >= threshold:
            return index
    return None


def _first_arm(
    left_frame: int | None,
    right_frame: int | None,
) -> str | None:
    if left_frame is None and right_frame is None:
        return None
    if left_frame is None:
        return "right"
    if right_frame is None:
        return "left"
    if abs(left_frame - right_frame) <= 5:
        return "both"
    return "left" if left_frame < right_frame else "right"


def derive_arm_phases(
    actions: list[list[float]],
) -> ArmPhaseLandmarks:
    if not actions or any(len(action) != 14 for action in actions):
        raise ValueError("invalid_action_shape")
    left_close = _first_gripper_close(actions, 6)
    right_close = _first_gripper_close(actions, 13)
    left_release = _first_gripper_release(actions, 6, left_close)
    right_release = _first_gripper_release(actions, 13, right_close)
    return ArmPhaseLandmarks(
        left_close_frame=left_close,
        left_release_frame=left_release,
        right_close_frame=right_close,
        right_release_frame=right_release,
        first_close_arm=_first_arm(left_close, right_close),
        first_release_arm=_first_arm(left_release, right_release),
    )


def derive_split(
    actions: list[list[float]],
    *,
    episode_length: int,
    visual_motion_onset_frame: int,
    visual_motion_peak_ratio: float,
    robotwin_task: str,
) -> SplitLandmarks:
    if not actions or any(len(action) != 14 for action in actions):
        raise ValueError("invalid_action_shape")
    if len(actions) != episode_length:
        raise ValueError("action_episode_length_mismatch")
    arm_phases = derive_arm_phases(actions)
    arms: list[tuple[int, str, int, int | None]] = []
    for name, joints, gripper in (
        ("left", tuple(range(0, 6)), 6),
        ("right", tuple(range(7, 13)), 13),
    ):
        try:
            motion = _first_sustained_motion(actions, joints)
        except ValueError:
            continue
        close = _first_gripper_close(actions, gripper)
        arms.append((motion, name, gripper, close))
    if not arms:
        raise ValueError("no_sustained_arm_motion")
    arms.sort()
    motion = arms[0][0]
    concurrent = [item for item in arms if item[0] <= motion + 5]
    arm = "both" if len(concurrent) > 1 else concurrent[0][1]
    close_candidates = [
        (close, gripper)
        for _, _, gripper, close in arms
        if close is not None and close > motion
    ]
    if close_candidates:
        close, gripper = min(close_candidates)
    else:
        close, gripper = None, None
    minimum_visible_context = (
        LIFT_POT_VISIBLE_CONTEXT_SOURCE_FRAMES
        if robotwin_task == "lift_pot"
        else MINIMUM_VISIBLE_CONTEXT_SOURCE_FRAMES
    )
    split_floor = 0
    if robotwin_task == "hanging_mug":
        if arm_phases.left_release_frame is None:
            raise ValueError("phase_split_unresolved")
        split_floor = (
            arm_phases.left_release_frame
            + HANGING_MUG_POST_RELEASE_CONTEXT_SOURCE_FRAMES
        )
    split = max(
        INPUT_SOURCE_FRAMES,
        episode_length - MAXIMUM_TARGET_OUTPUT_FRAMES,
        visual_motion_onset_frame + minimum_visible_context,
        split_floor,
    )
    latest_split = episode_length - MINIMUM_TARGET_OUTPUT_FRAMES - 1
    if split > latest_split:
        raise ValueError("insufficient_target_context")
    if split <= motion:
        raise ValueError("split_precedes_action_motion")
    return SplitLandmarks(
        active_arm=arm,
        motion_onset_frame=motion,
        visual_motion_onset_frame=visual_motion_onset_frame,
        split_source_frame=split,
        gripper_close_frame=close,
        gripper_dimension=gripper,
        visible_context_frames=split - visual_motion_onset_frame,
        visual_motion_peak_ratio=visual_motion_peak_ratio,
        arm_phases=arm_phases,
    )


def predicted_target_output_frames(
    episode_length: int,
    split_source_frame: int,
) -> int:
    duration = (episode_length - split_source_frame) / SOURCE_FPS
    return math.ceil(duration * OUTPUT_FPS - 1e-9)


def target_length_rejection(
    episode_length: int,
    split_source_frame: int,
) -> tuple[str | None, int]:
    frames = predicted_target_output_frames(episode_length, split_source_frame)
    if frames < MINIMUM_TARGET_OUTPUT_FRAMES + 1:
        return "target_too_short", frames
    if frames > MAXIMUM_TARGET_OUTPUT_FRAMES:
        return "target_too_long", frames
    return None, frames
