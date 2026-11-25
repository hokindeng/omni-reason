from __future__ import annotations

from dataclasses import dataclass

from .config import MIN_SOURCE_FRAMES, SEGMENT_FRAMES, TAIL_MERGE_MAX_FRAMES


@dataclass(frozen=True)
class SegmentPlan:
    index: int
    start_frame: int
    end_frame: int
    tail_merged: bool

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame


def plan_b(num_frames: int) -> tuple[SegmentPlan, ...]:
    """Return zero-based, left-closed/right-open Mode B frame ranges."""
    if num_frames < 0:
        raise ValueError("num_frames must be non-negative")
    if num_frames < MIN_SOURCE_FRAMES:
        return ()
    if num_frames <= SEGMENT_FRAMES:
        return (SegmentPlan(0, 0, num_frames, False),)

    full_segments, remainder = divmod(num_frames, SEGMENT_FRAMES)
    plans = [
        SegmentPlan(index, index * SEGMENT_FRAMES, (index + 1) * SEGMENT_FRAMES, False)
        for index in range(full_segments)
    ]
    if remainder == 0:
        return tuple(plans)
    if remainder <= TAIL_MERGE_MAX_FRAMES:
        previous = plans[-1]
        plans[-1] = SegmentPlan(
            previous.index,
            previous.start_frame,
            num_frames,
            True,
        )
    else:
        plans.append(
            SegmentPlan(len(plans), full_segments * SEGMENT_FRAMES, num_frames, False)
        )
    return tuple(plans)
