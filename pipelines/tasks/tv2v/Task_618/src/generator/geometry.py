"""Small deterministic 3D geometry helpers for Task_618."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float

    def as_list(self) -> list[float]:
        return [round(self.x, 9), round(self.y, 9), round(self.z, 9)]


def add(first: Vec3, second: Vec3) -> Vec3:
    return Vec3(first.x + second.x, first.y + second.y, first.z + second.z)


def subtract(first: Vec3, second: Vec3) -> Vec3:
    return Vec3(first.x - second.x, first.y - second.y, first.z - second.z)


def scale(value: Vec3, factor: float) -> Vec3:
    return Vec3(value.x * factor, value.y * factor, value.z * factor)


def dot(first: Vec3, second: Vec3) -> float:
    return first.x * second.x + first.y * second.y + first.z * second.z


def cross(first: Vec3, second: Vec3) -> Vec3:
    return Vec3(
        first.y * second.z - first.z * second.y,
        first.z * second.x - first.x * second.z,
        first.x * second.y - first.y * second.x,
    )


def norm(value: Vec3) -> float:
    return math.sqrt(dot(value, value))


def normalize(value: Vec3) -> Vec3:
    length = norm(value)
    if not math.isfinite(length) or length <= 1e-12:
        raise ValueError("cannot normalize a degenerate vector")
    return scale(value, 1.0 / length)


def rotate_z(value: Vec3, angle_radians: float) -> Vec3:
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    return Vec3(
        cosine * value.x - sine * value.y,
        sine * value.x + cosine * value.y,
        value.z,
    )


def polygon_area(points: Iterable[tuple[float, float]]) -> float:
    values = list(points)
    if len(values) < 3:
        return 0.0
    total = 0.0
    for index, current in enumerate(values):
        following = values[(index + 1) % len(values)]
        total += current[0] * following[1] - following[0] * current[1]
    return abs(total) * 0.5


def bbox(points: Iterable[tuple[float, float]]) -> tuple[float, float, float, float]:
    values = list(points)
    if not values:
        raise ValueError("cannot build an empty bounding box")
    xs = [point[0] for point in values]
    ys = [point[1] for point in values]
    return (min(xs), min(ys), max(xs), max(ys))


def intersection_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    return 0.0 if first_area <= 0.0 else intersection / first_area
