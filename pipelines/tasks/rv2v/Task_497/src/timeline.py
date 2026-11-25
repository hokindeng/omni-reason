"""Canonical frame-window policy for Task_497 source actions."""

from __future__ import annotations

from src.config import (
    LONG_CLIP_MIN_TAIL_FRAMES,
    LONG_CLIP_THRESHOLD,
    LONG_CLIP_WINDOW_FRAMES,
    MIN_FRAMES,
)


def canonical_windows(source_frames: int) -> list[dict]:
    """Return contiguous, lossless sample windows for one source action.

    Actions through 200 frames remain complete. Longer actions are split into
    consecutive 81-frame windows. A final remainder of 40 frames or more is a
    separate sample; a smaller remainder is appended to the preceding window.
    """
    if source_frames < MIN_FRAMES:
        raise ValueError(f"Candidate has fewer than {MIN_FRAMES} frames")
    if source_frames <= LONG_CLIP_THRESHOLD:
        lengths = [source_frames]
        policies = ["complete_source_action"]
    else:
        full_windows, remainder = divmod(source_frames, LONG_CLIP_WINDOW_FRAMES)
        lengths = [LONG_CLIP_WINDOW_FRAMES] * full_windows
        policies = ["aligned_81_frame_chunk"] * full_windows
        if remainder >= LONG_CLIP_MIN_TAIL_FRAMES:
            lengths.append(remainder)
            policies.append("aligned_tail_chunk")
        elif remainder:
            lengths[-1] += remainder
            policies[-1] = "aligned_tail_merged_under_40"
    windows, start = [], 0
    for index, (frames, policy) in enumerate(zip(lengths, policies)):
        windows.append({
            "segment_index": index,
            "segment_count": len(lengths),
            "source_window_start": start,
            "source_window_end_exclusive": start + frames,
            "frames": frames,
            "frame_policy": policy,
        })
        start += frames
    if start != source_frames:
        raise AssertionError("Canonical windows do not cover the complete source timeline")
    return windows


def canonical_window(source_frames: int, start: int, end: int) -> dict:
    for window in canonical_windows(source_frames):
        if (
            window["source_window_start"] == start
            and window["source_window_end_exclusive"] == end
        ):
            return window
    raise ValueError("Candidate source window is not a canonical Task_497 segment")
