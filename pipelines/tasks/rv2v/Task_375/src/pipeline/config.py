"""Frozen Task 375 real VIMA-Data replay contract."""

from __future__ import annotations

from fractions import Fraction


TASK_ID = "Task_375"
TASK_NAME = "prompt_conditioned_robot_subgoal_progress_visualization"
TASK_PREFIX = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "task375-vima-data-rv2v-reference-prompt-phase-panel"
PIPELINE_VERSION = "3.5.0"

SOURCE_REVISION = "f35cee89382278b8d63d6d6f9c27cfeda3deb3f5"
SOURCE_ARCHIVE_BYTES = 21_475_254_280
SOURCE_ARCHIVE_SHA256 = (
    "65d3f1bec7d95ca80214eb1ce1c5deb1a79f0ceb9517eb516b8a5e88dae52510"
)
POPULATION_INVENTORY_FILE_SHA256 = (
    "15a0094d6fa65e4ad0ba3a656f8a65778b89d019056a76e4d4ac74b907aea058"
)
POPULATION_INVENTORY_DIGEST = (
    "d64f29ca101b3255f8a373d58397b268d7445d4336c66b0e7f7195bf8d330311"
)
VIMA_BENCH_COMMIT = "97e0af11e126fd477c9d81eeabfb6c739021c680"
VIMA_BENCH_ARCHIVE_BYTES = 47_361_276
VIMA_BENCH_ARCHIVE_SHA256 = (
    "3cefd19d994392b90cb67e261411ae9856a6bc4c6b23906a49a863aea3fd6a4b"
)

FAMILY_COUNTS = {
    "follow_order": 50_000,
    "pick_in_order_then_restore": 50_000,
    "rearrange_then_restore": 50_000,
}
SOURCE_CANDIDATE_UNITS = sum(FAMILY_COUNTS.values())

BASE_FPS = 15
MAX_DURATION_SECONDS = 10
SCENE_HEIGHT = 480
SCENE_WIDTH = 960
PROMPT_HEIGHT = 120
STATUS_HEIGHT = 120
OUTPUT_HEIGHT = SCENE_HEIGHT + STATUS_HEIGHT
OUTPUT_WIDTH = SCENE_WIDTH
REFERENCE_HEIGHT = PROMPT_HEIGHT
REFERENCE_WIDTH = SCENE_WIDTH
CAPTURE_EVERY_SIM_STEPS = 12

PROMPT = (
    "Use the VIMA multimodal prompt shown in the Reference image to interpret this robot-task "
    "rollout. Add an English task-progress annotation only to the neutral status band below the "
    "robot scene. Preserve every captured Input frame in its exact order, keep the robot "
    "scene unchanged, show exactly one current semantic subgoal at a time, advance progress only "
    "when simulator goal state advances, and keep repeated attempts on the same stage. Do not "
    "cover, crop, loop, reorder, drop, or interpolate any Input frame."
)


def output_frame_rate(frame_count: int) -> Fraction:
    """Keep every native capture while bounding playback to ten seconds."""

    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError("frame_count must be a positive integer")
    return max(
        Fraction(BASE_FPS, 1),
        Fraction(frame_count, MAX_DURATION_SECONDS),
    )


def phase_labels(
    family: str,
    action_count: int,
    *,
    restore_action_index: int | None = None,
) -> tuple[str, ...]:
    """Derive semantic task stages without turning retries into fake subgoals."""

    if family not in FAMILY_COUNTS or action_count <= 0:
        raise ValueError("invalid VIMA family/action count")
    if family == "follow_order":
        if restore_action_index is not None:
            raise ValueError("follow-order does not use a restore boundary")
        if action_count != 2:
            raise ValueError("the frozen follow-order population requires two actions")
        return tuple(
            f"Match demonstrated state {index + 1}" for index in range(action_count)
        )
    if family == "pick_in_order_then_restore":
        if restore_action_index is not None:
            raise ValueError("pick-in-order-then-restore uses its final action as restore")
        if action_count not in (3, 4):
            raise ValueError("the frozen pick/restore population requires three or four actions")
        return (
            "Move object to target 1",
            "Move object to target 2",
            "Restore object to start",
        )
    if (
        restore_action_index is None
        or restore_action_index < 0
        or restore_action_index >= action_count
    ):
        raise ValueError("rearrange-then-restore requires a replay-derived restore boundary")
    return (
        "Match reference arrangement",
        "Restore original layout",
    )
