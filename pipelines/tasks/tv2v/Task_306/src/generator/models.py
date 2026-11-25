"""Immutable scene records used by construction, tracing, rendering, and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _number(value: float) -> float:
    """Use one stable precision at the metadata boundary."""
    rounded = round(float(value), 9)
    return 0.0 if rounded == 0.0 else rounded


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def as_json(self) -> list[float]:
        return [_number(self.x), _number(self.y)]


@dataclass(frozen=True)
class Emitter:
    origin: Point
    direction: Point

    def as_json(self) -> dict[str, Any]:
        return {
            "origin_xy": self.origin.as_json(),
            "direction_xy": self.direction.as_json(),
        }


@dataclass(frozen=True)
class Mirror:
    object_id: str
    center: Point
    endpoint_a: Point
    endpoint_b: Point
    tangent_angle_degrees: float
    path_order: int | None

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.object_id,
            "center_xy": self.center.as_json(),
            "endpoint_a_xy": self.endpoint_a.as_json(),
            "endpoint_b_xy": self.endpoint_b.as_json(),
            "tangent_angle_degrees": _number(self.tangent_angle_degrees),
            "path_order": self.path_order,
        }


@dataclass(frozen=True)
class Absorber:
    object_id: str
    minimum: Point
    maximum: Point
    terminal: bool

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.object_id,
            "minimum_xy": self.minimum.as_json(),
            "maximum_xy": self.maximum.as_json(),
            "terminal": self.terminal,
        }


@dataclass(frozen=True)
class Target:
    center: Point
    radius: float

    def as_json(self) -> dict[str, Any]:
        return {"center_xy": self.center.as_json(), "radius": _number(self.radius)}


@dataclass(frozen=True)
class RaySegment:
    start: Point
    end: Point
    length: float
    cumulative_start: float
    cumulative_end: float
    event: str
    object_id: str
    incoming_direction: Point
    outgoing_direction: Point | None
    reflection_angle_error_degrees: float | None

    def as_json(self) -> dict[str, Any]:
        return {
            "start_xy": self.start.as_json(),
            "end_xy": self.end.as_json(),
            "length": _number(self.length),
            "cumulative_start": _number(self.cumulative_start),
            "cumulative_end": _number(self.cumulative_end),
            "event": self.event,
            "object_id": self.object_id,
            "incoming_direction_xy": self.incoming_direction.as_json(),
            "outgoing_direction_xy": (
                self.outgoing_direction.as_json()
                if self.outgoing_direction is not None
                else None
            ),
            "reflection_angle_error_degrees": (
                _number(self.reflection_angle_error_degrees)
                if self.reflection_angle_error_degrees is not None
                else None
            ),
        }


@dataclass(frozen=True)
class RaySolution:
    segments: tuple[RaySegment, ...]
    termination: str
    terminal_object_id: str
    hit_target: bool
    reflection_count: int
    total_length: float

    def as_json(self) -> dict[str, Any]:
        return {
            "segments": [segment.as_json() for segment in self.segments],
            "termination": self.termination,
            "terminal_object_id": self.terminal_object_id,
            "hit_target": self.hit_target,
            "reflection_count": self.reflection_count,
            "total_length": _number(self.total_length),
        }


@dataclass(frozen=True)
class Scene:
    candidate_index: int
    candidate_id: str
    seed: int
    construction_attempt: int
    outcome: str
    requested_reflection_count: int
    mirror_count: int
    angle_precision_degrees: float
    emitter: Emitter
    mirrors: tuple[Mirror, ...]
    absorbers: tuple[Absorber, ...]
    target: Target
    solution: RaySolution

    def scene_layout_json(self) -> dict[str, Any]:
        return {
            "emitter": self.emitter.as_json(),
            "mirrors": [mirror.as_json() for mirror in self.mirrors],
            "absorbers": [absorber.as_json() for absorber in self.absorbers],
            "target": self.target.as_json(),
        }

    def optional_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "candidate_index": self.candidate_index,
            "construction_attempt": self.construction_attempt,
            "difficulty": {
                "mirror_count": self.mirror_count,
                "reflection_count": self.requested_reflection_count,
                "outcome": self.outcome,
                "angle_precision_degrees": _number(self.angle_precision_degrees),
            },
            "coordinate_system": {
                "units": "output_pixels",
                "origin": "top_left",
                "x_axis": "right",
                "y_axis": "down",
            },
            "scene_layout": self.scene_layout_json(),
            "ray_solution": self.solution.as_json(),
        }
