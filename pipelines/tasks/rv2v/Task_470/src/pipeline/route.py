"""Unique canonical route planning and rendering for Task 470."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .config import (
    AGENT_COLOR,
    AGENT_RADIUS,
    BACKGROUND_COLOR,
    BORDER_SIZE,
    BORDER_THICKNESS,
    CANONICAL_ROUTE_SPEED,
    DOOR_CENTER_Y,
    DOOR_HALF_EXTENT,
    MAX_TARGET_FRAMES,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    WALL_CENTER_X,
    WALL_COLOR,
    WALL_THICKNESS,
)


@dataclass(frozen=True)
class CanonicalRoute:
    start: np.ndarray
    doorway_center: np.ndarray
    goal: np.ndarray
    positions: np.ndarray
    first_leg_distance: float
    second_leg_distance: float
    first_leg_frames: int
    second_leg_frames: int

    @property
    def distance(self) -> float:
        return self.first_leg_distance + self.second_leg_distance

    @property
    def frame_count(self) -> int:
        return len(self.positions)

    @property
    def positions_sha256(self) -> str:
        return hashlib.sha256(
            np.ascontiguousarray(self.positions).tobytes(order="C")
        ).hexdigest()


def _leg(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, float, int]:
    distance = float(np.linalg.norm(end - start))
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("canonical route leg must have positive finite length")
    frames = max(1, int(np.ceil(distance / CANONICAL_ROUTE_SPEED)))
    fractions = np.arange(1, frames + 1, dtype=np.float64) / frames
    positions = start[None, :] + fractions[:, None] * (end - start)[None, :]
    positions[-1] = end
    return positions.astype(np.float32), distance, frames


def plan_canonical_route(start: np.ndarray, goal: np.ndarray) -> CanonicalRoute:
    """Return the one prescribed start -> door center -> goal polyline."""
    start = np.asarray(start, dtype=np.float64).reshape(2)
    goal = np.asarray(goal, dtype=np.float64).reshape(2)
    if not np.isfinite(start).all() or not np.isfinite(goal).all():
        raise ValueError("canonical route endpoints must be finite")
    if (start[0] < WALL_CENTER_X) == (goal[0] < WALL_CENTER_X):
        raise ValueError("canonical route endpoints must be in opposite rooms")
    doorway_center = np.array([WALL_CENTER_X, DOOR_CENTER_Y], dtype=np.float64)
    first, first_distance, first_frames = _leg(start, doorway_center)
    second, second_distance, second_frames = _leg(doorway_center, goal)
    positions = np.concatenate((first, second), axis=0)
    if len(positions) > MAX_TARGET_FRAMES:
        raise ValueError("canonical route exceeds the Target frame bound")
    if not np.array_equal(positions[first_frames - 1], doorway_center.astype(np.float32)):
        raise AssertionError("canonical route does not contain the exact doorway center")
    if not np.array_equal(positions[-1], goal.astype(np.float32)):
        raise AssertionError("canonical route does not end at the exact goal")
    steps = np.linalg.norm(
        np.diff(np.concatenate((start[None, :], positions), axis=0), axis=0), axis=1
    )
    if np.any(steps <= 0.0) or np.any(steps > CANONICAL_ROUTE_SPEED + 1e-5):
        raise ValueError("canonical route step size differs")
    return CanonicalRoute(
        start=start.astype(np.float32),
        doorway_center=doorway_center.astype(np.float32),
        goal=goal.astype(np.float32),
        positions=positions,
        first_leg_distance=first_distance,
        second_leg_distance=second_distance,
        first_leg_frames=first_frames,
        second_leg_frames=second_frames,
    )


def render_position(position: np.ndarray) -> np.ndarray:
    """Render the pinned fixed TwoRoom scene with one red Gaussian agent dot."""
    position = np.asarray(position, dtype=np.float32).reshape(2)
    if not np.isfinite(position).all():
        raise ValueError("render position must be finite")
    y, x = np.mgrid[0:SOURCE_HEIGHT, 0:SOURCE_WIDTH].astype(np.float32)
    frame = np.empty((SOURCE_HEIGHT, SOURCE_WIDTH, 3), dtype=np.uint8)
    frame[...] = np.asarray(BACKGROUND_COLOR, dtype=np.uint8)

    half_wall = WALL_THICKNESS // 2
    wall = (x >= WALL_CENTER_X - half_wall) & (x <= WALL_CENTER_X + half_wall)
    doorway = (y >= DOOR_CENTER_Y - DOOR_HALF_EXTENT) & (
        y <= DOOR_CENTER_Y + DOOR_HALF_EXTENT
    )
    wall &= ~doorway
    wall[:, BORDER_SIZE - BORDER_THICKNESS : BORDER_SIZE] = True
    wall[:, SOURCE_WIDTH - BORDER_SIZE : SOURCE_WIDTH - BORDER_SIZE + BORDER_THICKNESS] = True
    wall[BORDER_SIZE - BORDER_THICKNESS : BORDER_SIZE, :] = True
    wall[SOURCE_HEIGHT - BORDER_SIZE : SOURCE_HEIGHT - BORDER_SIZE + BORDER_THICKNESS, :] = True
    frame[wall] = np.asarray(WALL_COLOR, dtype=np.uint8)

    distance_squared = (x - position[0]) ** 2 + (y - position[1]) ** 2
    alpha = np.exp(
        -distance_squared / np.float32(2.0 * AGENT_RADIUS * AGENT_RADIUS)
    ).astype(np.float32)
    alpha /= alpha.max()
    base = frame.astype(np.float32)
    color = np.asarray(AGENT_COLOR, dtype=np.float32)
    frame = (base * (1.0 - alpha[..., None]) + color * alpha[..., None]).astype(
        np.uint8
    )
    return frame


def render_route(route: CanonicalRoute) -> np.ndarray:
    return np.stack([render_position(position) for position in route.positions])


__all__ = ["CanonicalRoute", "plan_canonical_route", "render_position", "render_route"]
