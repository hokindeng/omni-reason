"""Sparse-anchor layout and task-specific render statistics.

The module keeps its historical filename to preserve reviewable file lineage from
the superseded velocity-overlay implementation. It no longer estimates velocity.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import config


def anchor_indices(frame_count: int) -> tuple[int, ...]:
    """Return stride-four anchors plus the exact final frame.

    Keeping the final frame guarantees that every replaced position is bracketed
    by a visible left and right source anchor; the task never requires terminal
    extrapolation.
    """

    low, high = config.EXPECTED_WINDOW_LENGTH_RANGE
    if frame_count < low or frame_count > high:
        raise ValueError(f"frame_count must be in the balanced range [{low}, {high}]")
    indices = list(range(0, frame_count, config.ANCHOR_STRIDE))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return tuple(indices)


def source_index_for_input_position(frame_count: int) -> tuple[int, ...]:
    """Map every Input position to its retained source-frame index."""

    anchors = anchor_indices(frame_count)
    anchor_set = set(anchors)
    mapping: list[int] = []
    current = 0
    for position in range(frame_count):
        if position in anchor_set:
            current = position
        mapping.append(current)
    return tuple(mapping)


@dataclass(frozen=True)
class RenderStats:
    frame_count: int
    anchor_count: int
    replaced_position_count: int
    replaced_fraction: float
    maximum_missing_run: int
    final_anchor_gap: int

    @classmethod
    def for_frame_count(cls, frame_count: int) -> "RenderStats":
        anchors = anchor_indices(frame_count)
        gaps = [right - left - 1 for left, right in zip(anchors, anchors[1:])]
        replaced = sum(gaps)
        return cls(
            frame_count=frame_count,
            anchor_count=len(anchors),
            replaced_position_count=replaced,
            replaced_fraction=round(replaced / frame_count, 9),
            maximum_missing_run=max(gaps),
            final_anchor_gap=anchors[-1] - anchors[-2],
        )

    def as_metadata(self) -> dict[str, int | float]:
        return {
            "anchor_stride": config.ANCHOR_STRIDE,
            "anchor_count": self.anchor_count,
            "replaced_position_count": self.replaced_position_count,
            "replaced_fraction": self.replaced_fraction,
            "maximum_missing_run": self.maximum_missing_run,
            "final_anchor_gap": self.final_anchor_gap,
        }
