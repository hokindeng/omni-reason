"""Mode B frame segmentation for synchronized PhysInOne RGB/mask scenes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameSegment:
    """One zero-based, half-open frame interval from an original scene."""

    index: int
    count: int
    start: int
    end: int
    tail_merged: bool

    @property
    def frame_count(self) -> int:
        return self.end - self.start


def plan_mode_b(frame_count: int) -> tuple[FrameSegment, ...]:
    """Plan continuous, non-overlapping Mode B intervals for one source sample.

    Samples shorter than ten frames are excluded. Complete 81-frame blocks are
    emitted from frame zero. A final remainder of at most 40 frames is merged
    into the preceding block; a larger remainder becomes its own segment.
    """

    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 0:
        raise ValueError("frame_count must be a non-negative integer")
    if frame_count < 10:
        return ()
    whole, remainder = divmod(frame_count, 81)
    ranges = [[index * 81, (index + 1) * 81] for index in range(whole)]
    merged_index: int | None = None
    if remainder:
        if ranges and remainder <= 40:
            ranges[-1][1] = frame_count
            merged_index = len(ranges) - 1
        else:
            ranges.append([whole * 81, frame_count])
    return tuple(
        FrameSegment(
            index=index,
            count=len(ranges),
            start=start,
            end=end,
            tail_merged=index == merged_index,
        )
        for index, (start, end) in enumerate(ranges)
    )


def validate_complete_coverage(frame_count: int, segments: tuple[FrameSegment, ...]) -> None:
    """Reject any Mode B plan with a gap, overlap, or invalid short segment."""

    if frame_count < 10:
        if segments:
            raise ValueError("excluded source unexpectedly has segments")
        return
    cursor = 0
    for segment in segments:
        if segment.start != cursor or segment.end <= segment.start:
            raise ValueError("Mode B plan has a gap, overlap, or empty interval")
        if segment.frame_count < 10:
            raise ValueError("Mode B output segment has fewer than ten frames")
        cursor = segment.end
    if cursor != frame_count:
        raise ValueError("Mode B plan does not cover the complete source")
