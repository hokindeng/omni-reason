"""Finite deterministic inventory of 3,500 original procedural houses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from .geometry import Polygon, Scene, Segment, split_interior_doorways


EXPECTED_UNITS = 3500
ROOM_TYPES = (
    "living room", "kitchen", "bedroom", "bathroom", "dining room",
    "study", "office", "laundry room", "store room",
)


def _number(index: int, label: str, modulus: int) -> int:
    digest = hashlib.sha256(f"task243-procedural-v1:{index}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def split_for_index(index: int) -> str:
    return "train" if index < 3000 else "validation" if index < 3250 else "test"


@dataclass(frozen=True)
class Candidate:
    index: int
    candidate_id: str
    sample_id: str
    split: str
    seed: int
    rows: int
    columns: int
    widths_mm: tuple[int, ...]
    heights_mm: tuple[int, ...]
    wall_height_mm: int

    def stable_payload(self) -> dict:
        return {
            "layout_algorithm": "orthogonal-grid-snake-v2",
            "index": self.index,
            "candidate_id": self.candidate_id,
            "sample_id": self.sample_id,
            "split": self.split,
            "seed": self.seed,
            "rows": self.rows,
            "columns": self.columns,
            "widths_mm": list(self.widths_mm),
            "heights_mm": list(self.heights_mm),
            "wall_height_mm": self.wall_height_mm,
        }

    @property
    def config_sha256(self) -> str:
        encoded = json.dumps(self.stable_payload(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def candidate_for_index(index: int) -> Candidate:
    if not 0 <= index < EXPECTED_UNITS:
        raise IndexError(f"candidate index must be in 0..{EXPECTED_UNITS - 1}")
    columns = 2 + _number(index, "columns", 3)
    rows = 2 + _number(index, "rows", 2)
    widths = tuple(3000 + _number(index, f"width-{column}", 2001) for column in range(columns))
    heights = tuple(2800 + _number(index, f"height-{row}", 1701) for row in range(rows))
    return Candidate(
        index=index,
        candidate_id=f"candidate-{index:09d}",
        sample_id=f"Task_243_walkthrough_to_floorplan_reconstruction_{index + 1:09d}",
        split=split_for_index(index),
        seed=int.from_bytes(hashlib.sha256(f"task243-seed:{index}".encode()).digest()[:8], "big"),
        rows=rows,
        columns=columns,
        widths_mm=widths,
        heights_mm=heights,
        wall_height_mm=2600 + _number(index, "wall-height", 801),
    )


def enumerate_candidates(num_samples: int | None = None) -> list[Candidate]:
    count = EXPECTED_UNITS if num_samples is None else num_samples
    if not 0 <= count <= EXPECTED_UNITS:
        raise ValueError(f"--num-samples must be between 0 and {EXPECTED_UNITS}")
    return [candidate_for_index(index) for index in range(count)]


def _centered_segment(
    fixed: float, low: float, high: float, width: float, vertical: bool, kind: str,
    z_min: float, z_max: float,
) -> Segment:
    center = (low + high) / 2
    start, end = center - width / 2, center + width / 2
    if vertical:
        return Segment(np.array([fixed, start]), np.array([fixed, end]), kind, z_min, z_max)
    return Segment(np.array([start, fixed]), np.array([end, fixed]), kind, z_min, z_max)


def scene_for_candidate(candidate: Candidate) -> Scene:
    xs = np.concatenate([[0.0], np.cumsum(candidate.widths_mm, dtype=float)])
    ys = np.concatenate([[0.0], np.cumsum(candidate.heights_mm, dtype=float)])
    rooms: list[Polygon] = []
    walls: dict[tuple, Segment] = {}
    wall_counts: dict[tuple, int] = {}
    doors: list[Segment] = []
    windows: list[Segment] = []

    for row in range(candidate.rows):
        for column in range(candidate.columns):
            room_id = row * candidate.columns + column
            vertices = np.array([
                [xs[column], ys[row]], [xs[column + 1], ys[row]],
                [xs[column + 1], ys[row + 1]], [xs[column], ys[row + 1]],
            ], dtype=float)
            room_type = ROOM_TYPES[_number(candidate.index, f"room-type-{room_id}", len(ROOM_TYPES))]
            if room_id < 3:
                room_type = ("living room", "kitchen", "bedroom")[room_id]
            rooms.append(Polygon(room_id, room_type, vertices))
            for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
                a, b = tuple(start), tuple(end)
                key = tuple(sorted((a, b)))
                walls[key] = Segment(np.asarray(a), np.asarray(b), "wall")
                wall_counts[key] = wall_counts.get(key, 0) + 1

            window_width = 900 + _number(candidate.index, f"window-{room_id}", 501)
            window_top = min(2100.0, candidate.wall_height_mm - 300.0)
            if row == 0:
                windows.append(_centered_segment(ys[0], xs[column], xs[column + 1], window_width, False, "window", 900.0, window_top))
            elif row == candidate.rows - 1:
                windows.append(_centered_segment(ys[-1], xs[column], xs[column + 1], window_width, False, "window", 900.0, window_top))
            if column == 0:
                windows.append(_centered_segment(xs[0], ys[row], ys[row + 1], window_width, True, "window", 900.0, window_top))
            elif column == candidate.columns - 1:
                windows.append(_centered_segment(xs[-1], ys[row], ys[row + 1], window_width, True, "window", 900.0, window_top))

    # Horizontal doors connect each row. One alternating vertical door between
    # adjacent rows produces a short snake traversal instead of repeated
    # backtracking across the complete house.
    door_height = min(2150.0, candidate.wall_height_mm - 250.0)
    for row in range(candidate.rows):
        for column in range(1, candidate.columns):
            room_id = row * candidate.columns + column
            door_width = 850 + _number(candidate.index, f"door-{room_id}", 251)
            doors.append(_centered_segment(
                xs[column], ys[row], ys[row + 1], door_width, True, "door",
                0.0, door_height,
            ))
    for row in range(1, candidate.rows):
        column = candidate.columns - 1 if row % 2 else 0
        room_id = row * candidate.columns + column
        door_width = 850 + _number(candidate.index, f"row-door-{row}", 251)
        doors.append(_centered_segment(
            ys[row], xs[column], xs[column + 1], door_width, False, "door",
            0.0, door_height,
        ))

    ordered_walls = tuple(walls[key] for key in sorted(walls))
    split_walls = split_interior_doorways(ordered_walls, wall_counts, doors)
    return Scene(
        scene_id=candidate.index,
        scene_name=candidate.candidate_id,
        split=candidate.split,
        rooms=tuple(rooms),
        walls=split_walls,
        doors=tuple(doors),
        windows=tuple(windows),
        wall_height_mm=float(candidate.wall_height_mm),
        source_digest=candidate.config_sha256,
    )
