"""Deterministic trajectory-isolated Task 538 candidate construction."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from .config import DEFAULT_CONFIG, PipelineConfig


DIFFICULTY_ORDER = {"easy": 0, "hard": 1}


def balanced_segment_ranges(
    frame_count: int,
    *,
    minimum: int = DEFAULT_CONFIG.minimum_segment_frames,
    maximum: int = DEFAULT_CONFIG.maximum_segment_frames,
) -> tuple[tuple[int, int], ...]:
    """Cover one accepted run once with balanced 5--10 second clips."""
    if frame_count < minimum:
        return ()
    count = math.ceil(frame_count / maximum)
    base, remainder = divmod(frame_count, count)
    if base < minimum or base + bool(remainder) > maximum:
        raise ValueError(f"cannot balance {frame_count} frames")
    start = 0
    result = []
    for index in range(count):
        length = base + (index < remainder)
        result.append((start, start + length))
        start += length
    if start != frame_count:
        raise AssertionError("segment coverage drift")
    return tuple(result)


def trajectory_split(source_id: str) -> str:
    """Stable whole-trajectory 90/5/5 assignment."""
    bucket = int.from_bytes(hashlib.sha256(source_id.encode("utf-8")).digest()[:8], "big") % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "validation"
    return "test"


def source_sort_key(row: dict[str, object]) -> tuple[str, int, int]:
    difficulty = str(row["difficulty"])
    trajectory = str(row["trajectory"])
    if difficulty not in DIFFICULTY_ORDER or not trajectory.startswith("P"):
        raise ValueError("invalid TartanAir V2 source identity")
    return str(row["environment"]), DIFFICULTY_ORDER[difficulty], int(trajectory[1:])


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    source_id: str
    split: str
    start_frame_id: int
    end_frame_id_exclusive: int

    @property
    def sample_id(self) -> str:
        return f"Task_538_stereo_rgb_to_metric_depth_video_{self.ordinal:09d}"

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(range(self.start_frame_id, self.end_frame_id_exclusive))


def build_candidates(
    rows: list[dict[str, object]], *, config: PipelineConfig = DEFAULT_CONFIG
) -> list[Candidate]:
    config.validate()
    result: list[Candidate] = []
    for row in sorted(rows, key=source_sort_key):
        source_id = str(row["source_id"])
        if row.get("accepted") is not True:
            continue
        first = int(row["first_frame_id"])
        count = int(row["accepted_contiguous_frame_count"])
        for start, stop in balanced_segment_ranges(
            count,
            minimum=config.minimum_segment_frames,
            maximum=config.maximum_segment_frames,
        ):
            result.append(
                Candidate(
                    ordinal=len(result),
                    source_id=source_id,
                    split=trajectory_split(source_id),
                    start_frame_id=first + start,
                    end_frame_id_exclusive=first + stop,
                )
            )
    return result
