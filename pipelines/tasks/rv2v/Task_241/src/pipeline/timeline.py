"""Semantic hint cuts and exact frame-to-source mappings."""

from __future__ import annotations

import hashlib
import math

from .config import (
    CUT_RATIOS_PERCENT,
    INPUT_CLEAN_FRAMES,
    INPUT_FRAME_COUNT,
    REFERENCE_CLEAN_FRAMES,
    REFERENCE_FRAME_COUNT,
    REFERENCE_OUTPUT_FRAMES,
    TARGET_BOUNDARY_FRAMES,
    TARGET_FRAME_COUNT,
    TARGET_OUTPUT_FRAMES,
)


def ratio_for_candidate(candidate_identity: str) -> int:
    digest = hashlib.sha256(candidate_identity.encode("utf-8")).digest()
    return CUT_RATIOS_PERCENT[int.from_bytes(digest[:8], "big") % len(CUT_RATIOS_PERCENT)]


def semantic_cut(length: int, ratio_percent: int) -> dict[str, int]:
    if length < 4:
        raise ValueError("semantic continuation requires trajectory length >= 4")
    if ratio_percent not in CUT_RATIOS_PERCENT:
        raise ValueError("cut ratio is outside the frozen contract")
    rounded = math.floor(length * ratio_percent / 100 + 0.5)
    prefix_state_count = min(max(rounded, 2), length - 2)
    return {
        "ratio_percent": ratio_percent,
        "prefix_state_count": prefix_state_count,
        "boundary_hint": prefix_state_count - 1,
    }


def _hint_frames(start: int, end: int, frame_count: int) -> list[dict[str, object]]:
    if start > end or frame_count <= 0:
        raise ValueError("hint frame range must be non-empty")
    state_count = end - start + 1
    frames = []
    for frame in range(frame_count):
        relative_start = math.floor(frame * state_count / frame_count)
        relative_end = max(
            relative_start,
            math.ceil((frame + 1) * state_count / frame_count) - 1,
        )
        source_start = start + min(relative_start, state_count - 1)
        source_end = start + min(relative_end, state_count - 1)
        frames.append({
            "kind": "hint",
            "source_hint_start": source_start,
            "source_hint_end": source_end,
            "display_hint": source_end,
        })
    return frames


def input_frame_map(boundary_hint: int) -> list[dict[str, object]]:
    frames = [{"kind": "clean"} for _ in range(INPUT_CLEAN_FRAMES)]
    frames.extend(_hint_frames(0, boundary_hint, INPUT_FRAME_COUNT - INPUT_CLEAN_FRAMES))
    return frames


def target_frame_map(boundary_hint: int, length: int) -> list[dict[str, object]]:
    if boundary_hint + 1 >= length:
        raise ValueError("Target must contain at least one unseen hint")
    frames = [
        {
            "kind": "hint",
            "source_hint_start": boundary_hint,
            "source_hint_end": boundary_hint,
            "display_hint": boundary_hint,
            "declared_boundary_overlap": True,
        }
        for _ in range(TARGET_BOUNDARY_FRAMES)
    ]
    suffix_frames = TARGET_FRAME_COUNT - TARGET_BOUNDARY_FRAMES - TARGET_OUTPUT_FRAMES
    frames.extend(_hint_frames(boundary_hint + 1, length - 1, suffix_frames))
    frames.extend(
        {
            "kind": "output",
            "source_hint_start": length - 1,
            "source_hint_end": length - 1,
            "display_hint": length - 1,
            "reveals_official_output": True,
        }
        for _ in range(TARGET_OUTPUT_FRAMES)
    )
    return frames


def reference_frame_map(length: int) -> list[dict[str, object]]:
    if length < 1:
        raise ValueError("Reference trajectory must be non-empty")
    frames = [{"kind": "clean"} for _ in range(REFERENCE_CLEAN_FRAMES)]
    hint_frames = REFERENCE_FRAME_COUNT - REFERENCE_CLEAN_FRAMES - REFERENCE_OUTPUT_FRAMES
    frames.extend(_hint_frames(0, length - 1, hint_frames))
    frames.extend(
        {
            "kind": "output",
            "source_hint_start": length - 1,
            "source_hint_end": length - 1,
            "display_hint": length - 1,
            "reveals_official_output": True,
        }
        for _ in range(REFERENCE_OUTPUT_FRAMES)
    )
    return frames


def validate_frame_map(frame_map: list[dict[str, object]], expected_frames: int) -> None:
    if len(frame_map) != expected_frames:
        raise ValueError("frame map length differs from media contract")
    covered: list[int] = []
    for frame in frame_map:
        if frame["kind"] not in {"clean", "hint", "output"}:
            raise ValueError("unknown frame-map kind")
        if frame["kind"] != "clean":
            start = int(frame["source_hint_start"])
            end = int(frame["source_hint_end"])
            display = int(frame["display_hint"])
            if not start <= display <= end:
                raise ValueError("display hint is outside its declared source range")
            covered.extend(range(start, end + 1))
    if covered and any(current > following for current, following in zip(covered, covered[1:])):
        raise ValueError("frame map is not monotone")
