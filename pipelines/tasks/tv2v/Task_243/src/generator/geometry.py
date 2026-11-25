"""Geometry records shared by the procedural planner and renderer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Polygon:
    semantic_id: int
    room_type: str
    vertices: np.ndarray


@dataclass(frozen=True)
class Segment:
    start: np.ndarray
    end: np.ndarray
    kind: str
    z_min: float = 0.0
    z_max: float = 0.0


@dataclass(frozen=True)
class Scene:
    scene_id: int
    scene_name: str
    split: str
    rooms: tuple[Polygon, ...]
    walls: tuple[Segment, ...]
    doors: tuple[Segment, ...]
    windows: tuple[Segment, ...]
    wall_height_mm: float
    source_digest: str


def split_interior_doorways(
    walls: Iterable[Segment], wall_counts: dict, doors: Iterable[Segment],
) -> tuple[Segment, ...]:
    """Remove door intervals only from boundaries shared by two rooms."""
    result: list[Segment] = []
    for wall in walls:
        a, b = tuple(np.round(wall.start, 3)), tuple(np.round(wall.end, 3))
        key = tuple(sorted((a, b)))
        vector = wall.end - wall.start
        length = float(np.linalg.norm(vector))
        if length <= 1e-6 or wall_counts.get(key, 0) < 2:
            result.append(wall)
            continue
        unit = vector / length
        intervals = []
        for door in doors:
            relative = np.vstack([door.start - wall.start, door.end - wall.start])
            perpendicular = np.abs(relative[:, 0] * unit[1] - relative[:, 1] * unit[0])
            if float(perpendicular.max()) > 120.0:
                continue
            projected = np.sort(relative @ unit)
            start, end = max(0.0, float(projected[0])), min(length, float(projected[1]))
            if end - start >= 100.0:
                intervals.append((start, end))
        if not intervals:
            result.append(wall)
            continue
        merged: list[list[float]] = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        cursor = 0.0
        for start, end in merged:
            if start - cursor >= 50.0:
                result.append(Segment(wall.start + cursor * unit, wall.start + start * unit, "wall"))
            cursor = end
        if length - cursor >= 50.0:
            result.append(Segment(wall.start + cursor * unit, wall.end.copy(), "wall"))
    return tuple(result)
