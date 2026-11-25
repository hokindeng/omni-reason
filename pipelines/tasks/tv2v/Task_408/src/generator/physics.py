"""Analytical 2D immersed-area, hydrostatic, and motion functions."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from . import config
from .models import ObjectState, ShapeSpec


def shape_bounds(shape: ShapeSpec) -> tuple[float, float, float, float]:
    """Return local min-x, min-y, max-x, max-y."""
    return (
        -shape.width / 2.0,
        -shape.height / 2.0,
        shape.width / 2.0,
        shape.height / 2.0,
    )


def shape_area(shape: ShapeSpec) -> float:
    if shape.kind == "rectangle":
        return shape.width * shape.height
    if shape.kind == "circle":
        radius = shape.width / 2.0
        if abs(shape.width - shape.height) > 1e-12:
            raise ValueError("circle width and height must match")
        return math.pi * radius * radius
    if shape.kind == "triangle":
        return shape.width * shape.height / 2.0
    raise ValueError(f"unsupported shape: {shape.kind}")


def _polygon_area(points: Sequence[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    return (
        abs(
            sum(
                first[0] * second[1] - second[0] * first[1]
                for first, second in zip(points, points[1:] + points[:1], strict=True)
            )
        )
        / 2.0
    )


def _clip_below(
    points: Sequence[tuple[float, float]], cutoff_y: float
) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for start, end in zip(points, points[1:] + points[:1], strict=True):
        start_inside = start[1] >= cutoff_y
        end_inside = end[1] >= cutoff_y
        if start_inside:
            result.append(start)
        if start_inside != end_inside:
            fraction = (cutoff_y - start[1]) / (end[1] - start[1])
            result.append(
                (
                    start[0] + fraction * (end[0] - start[0]),
                    cutoff_y,
                )
            )
    return result


def submerged_area(shape: ShapeSpec, local_cutoff_y: float) -> float:
    """Area at local y >= cutoff, where output y increases downward."""
    half_height = shape.height / 2.0
    if local_cutoff_y <= -half_height:
        return shape_area(shape)
    if local_cutoff_y >= half_height:
        return 0.0
    if shape.kind == "rectangle":
        return shape.width * (half_height - local_cutoff_y)
    if shape.kind == "circle":
        radius = shape.width / 2.0
        c = max(-radius, min(radius, local_cutoff_y))
        return radius * radius * math.acos(c / radius) - c * math.sqrt(
            max(0.0, radius * radius - c * c)
        )
    if shape.kind == "triangle":
        points = [
            (0.0, -half_height),
            (-shape.width / 2.0, half_height),
            (shape.width / 2.0, half_height),
        ]
        return _polygon_area(_clip_below(points, local_cutoff_y))
    raise ValueError(f"unsupported shape: {shape.kind}")


def solve_cut_for_fraction(shape: ShapeSpec, fraction: float) -> tuple[float, float]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("floating fraction must be strictly between zero and one")
    target = shape_area(shape) * fraction
    low = -shape.height / 2.0
    high = shape.height / 2.0
    for _ in range(config.AREA_ROOT_ITERATIONS):
        midpoint = (low + high) / 2.0
        if submerged_area(shape, midpoint) > target:
            low = midpoint
        else:
            high = midpoint
    cutoff = (low + high) / 2.0
    observed = submerged_area(shape, cutoff)
    return cutoff, abs(observed / shape_area(shape) - fraction)


def classify_density(object_density: int, liquid_density: int) -> str:
    if object_density == liquid_density:
        return "hover"
    return "float" if object_density < liquid_density else "sink"


def solve_surface_y(
    objects: Sequence[ObjectState], centers_y: Sequence[float], initial_surface_y: float
) -> tuple[float, float]:
    if len(objects) != len(centers_y):
        raise ValueError("object and center arrays differ")
    maximum_area = sum(item.total_area for item in objects)

    def residual(surface_y: float) -> float:
        immersed = sum(
            submerged_area(item.shape, surface_y - center_y)
            for item, center_y in zip(objects, centers_y, strict=True)
        )
        return (initial_surface_y - surface_y) * config.TANK_INNER_WIDTH - immersed

    low = initial_surface_y - maximum_area / config.TANK_INNER_WIDTH
    high = initial_surface_y
    low_residual = residual(low)
    high_residual = residual(high)
    if high_residual == 0.0:
        return high, 0.0
    if low_residual == 0.0:
        return low, 0.0
    if low_residual < -1e-7 or high_residual > 1e-7:
        raise ValueError("surface root is not bracketed")
    for _ in range(config.SURFACE_ROOT_ITERATIONS):
        midpoint = (low + high) / 2.0
        if residual(midpoint) > 0.0:
            low = midpoint
        else:
            high = midpoint
    surface = (low + high) / 2.0
    return surface, abs(residual(surface))


def critical_position(
    *,
    initial: float,
    equilibrium: float,
    time_seconds: float,
    omega: float,
    initial_velocity: float,
) -> float:
    offset = initial - equilibrium
    coefficient = initial_velocity + omega * offset
    return equilibrium + (offset + coefficient * time_seconds) * math.exp(
        -omega * time_seconds
    )


def monotonic_critical_position(
    *, initial: float, equilibrium: float, time_seconds: float, omega: float
) -> float:
    return critical_position(
        initial=initial,
        equilibrium=equilibrium,
        time_seconds=time_seconds,
        omega=omega,
        initial_velocity=0.0,
    )


def fixed_bisection(
    function: Callable[[float], float], low: float, high: float, iterations: int
) -> float:
    """Small public helper used by independent tests."""
    for _ in range(iterations):
        midpoint = (low + high) / 2.0
        if function(midpoint) > 0.0:
            high = midpoint
        else:
            low = midpoint
    return (low + high) / 2.0
