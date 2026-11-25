"""Frozen Gate B Draft parameters for Task 91."""
from __future__ import annotations

TASK_ID = "Task_91"
TASK_NAME = "sparse_frame_motion_restoration"
PIPELINE_VERSION = "0.4.2"
PROMPT = (
    "The Input is a 2-second video in which approximately 40% of temporal positions "
    "across three intervals have been replaced by repeated frozen frames. "
    "Restore plausible continuous motion at those positions while preserving "
    "every original visible frame unchanged. Return a video with exactly the "
    "same duration, frame rate, frame count, resolution, and timeline as the Input."
)
WINDOW_SECONDS = 2.0
REPLACEMENT_RATIO = 0.40
FREEZE_INTERVAL_COUNT = 3


def window_frames(fps: float, remaining_frames: int) -> int:
    """Return one exact two-second window, or zero for an incomplete tail."""
    if fps <= 0 or remaining_frames <= 0:
        raise ValueError("positive fps and remaining frames required")
    required = round(WINDOW_SECONDS * fps)
    if required < 8:
        raise ValueError("two-second window has too few frames")
    return required if remaining_frames >= required else 0


def _balanced_parts(total: int, count: int) -> list[int]:
    base, remainder = divmod(total, count)
    return [base + (1 if index < remainder else 0) for index in range(count)]


def freeze_intervals(total_frames: int) -> tuple[tuple[int, int], ...]:
    """Place the nearest whole-frame approximation to 40% in three intervals."""
    if total_frames < 8:
        raise ValueError("window has too few frames")
    frozen = min(total_frames - 2, max(FREEZE_INTERVAL_COUNT, round(total_frames * REPLACEMENT_RATIO)))
    freeze_lengths = _balanced_parts(frozen, FREEZE_INTERVAL_COUNT)
    normal_lengths = _balanced_parts(total_frames - frozen, FREEZE_INTERVAL_COUNT + 1)
    if normal_lengths[0] < 1 or normal_lengths[-1] < 1:
        raise ValueError("layout must preserve first and last frames")
    intervals: list[tuple[int, int]] = []
    cursor = normal_lengths[0]
    for index, freeze_length in enumerate(freeze_lengths):
        intervals.append((cursor, cursor + freeze_length))
        cursor += freeze_length + normal_lengths[index + 1]
    if cursor != total_frames:
        raise AssertionError("freeze layout does not cover the full window")
    return tuple(intervals)
