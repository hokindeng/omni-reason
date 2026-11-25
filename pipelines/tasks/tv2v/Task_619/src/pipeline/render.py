"""Deterministic antialiased renderer for progressive CAD primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw
from sketchgraphs.data import EntityType
from sketchgraphs.data.sequence import EdgeOp, NodeOp

from .config import (
    BACKGROUND_COLOR,
    HEIGHT,
    INPUT_COLOR,
    MARGIN_PIXELS,
    PRIMITIVE_COLORS,
    SUPERSAMPLE,
    WIDTH,
)


SUPPORTED = {EntityType.Point, EntityType.Line, EntityType.Circle, EntityType.Arc}


@dataclass(frozen=True)
class Primitive:
    kind: str
    parameters: dict[str, object]
    construction: bool


def extract_primitives(sequence: Iterable[object]) -> tuple[Primitive, ...]:
    primitives: list[Primitive] = []
    for operation in sequence:
        if isinstance(operation, NodeOp) and operation.label in SUPPORTED:
            params = dict(operation.parameters)
            values = [value for value in params.values() if isinstance(value, (int, float))]
            if not all(math.isfinite(float(value)) for value in values):
                raise ValueError("primitive parameters must be finite")
            primitives.append(
                Primitive(
                    kind=operation.label.name,
                    parameters=params,
                    construction=bool(params.get("isConstruction", False)),
                )
            )
    if not primitives:
        raise ValueError("source sequence contains no supported primitive")
    return tuple(primitives)


def count_constraints(sequence: Iterable[object]) -> int:
    return sum(isinstance(operation, EdgeOp) for operation in sequence)


def _line_points(params: dict[str, object]) -> list[tuple[float, float]]:
    px, py = float(params["pntX"]), float(params["pntY"])
    dx, dy = float(params["dirX"]), float(params["dirY"])
    start, end = float(params["startParam"]), float(params["endParam"])
    return [(px + start * dx, py + start * dy), (px + end * dx, py + end * dy)]


def _circle_points(params: dict[str, object], count: int = 256) -> list[tuple[float, float]]:
    cx, cy, radius = float(params["xCenter"]), float(params["yCenter"]), abs(float(params["radius"]))
    if radius <= 0:
        raise ValueError("circle radius must be positive")
    return [
        (cx + radius * math.cos(2 * math.pi * i / count), cy + radius * math.sin(2 * math.pi * i / count))
        for i in range(count + 1)
    ]


def _arc_points(params: dict[str, object], count: int = 192) -> list[tuple[float, float]]:
    cx, cy, radius = float(params["xCenter"]), float(params["yCenter"]), abs(float(params["radius"]))
    if radius <= 0:
        raise ValueError("arc radius must be positive")
    base = math.atan2(float(params["yDir"]), float(params["xDir"]))
    start, end = float(params["startParam"]), float(params["endParam"])
    if bool(params.get("clockwise", False)):
        start, end = -end, -start
    while end < start:
        end += 2 * math.pi
    span = end - start
    steps = max(24, int(count * min(span, 2 * math.pi) / (2 * math.pi)))
    return [
        (cx + radius * math.cos(base + start + span * i / steps), cy + radius * math.sin(base + start + span * i / steps))
        for i in range(steps + 1)
    ]


def primitive_points(primitive: Primitive) -> list[tuple[float, float]]:
    params = primitive.parameters
    if primitive.kind == "Point":
        return [(float(params["x"]), float(params["y"]))]
    if primitive.kind == "Line":
        return _line_points(params)
    if primitive.kind == "Circle":
        return _circle_points(params)
    if primitive.kind == "Arc":
        return _arc_points(params)
    raise ValueError(f"unsupported primitive kind: {primitive.kind}")


def bounds_for(primitives: Iterable[Primitive]) -> tuple[float, float, float, float]:
    points = [point for primitive in primitives for point in primitive_points(primitive)]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    minimum_x, maximum_x = min(xs), max(xs)
    minimum_y, maximum_y = min(ys), max(ys)
    extent = max(maximum_x - minimum_x, maximum_y - minimum_y)
    if extent <= 1e-12:
        extent = max(1.0, max(abs(minimum_x), abs(minimum_y), 1.0) * 0.1)
    center_x = (minimum_x + maximum_x) / 2
    center_y = (minimum_y + maximum_y) / 2
    half = extent / 2
    return center_x - half, center_y - half, center_x + half, center_y + half


def _transform(point: tuple[float, float], bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    minimum_x, minimum_y, maximum_x, maximum_y = bounds
    scale = (min(WIDTH, HEIGHT) - 2 * MARGIN_PIXELS) * SUPERSAMPLE / (maximum_x - minimum_x)
    x = (point[0] - minimum_x) * scale + MARGIN_PIXELS * SUPERSAMPLE
    y = (maximum_y - point[1]) * scale + MARGIN_PIXELS * SUPERSAMPLE
    return x, y


def _segments(points: list[tuple[float, float]], dash: float = 18.0, gap: float = 11.0):
    remaining = dash
    drawing = True
    for first, second in zip(points, points[1:]):
        x1, y1 = first
        x2, y2 = second
        length = math.hypot(x2 - x1, y2 - y1)
        if length <= 0:
            continue
        consumed = 0.0
        while consumed < length:
            take = min(remaining, length - consumed)
            a = consumed / length
            b = (consumed + take) / length
            if drawing:
                yield ((x1 + (x2 - x1) * a, y1 + (y2 - y1) * a), (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b))
            consumed += take
            remaining -= take
            if remaining <= 1e-9:
                drawing = not drawing
                remaining = dash if drawing else gap


def render_frame(
    primitives: tuple[Primitive, ...],
    visible_count: int,
    *,
    semantic_color: bool,
    bounds: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    if not 0 <= visible_count <= len(primitives):
        raise ValueError("visible_count is outside the construction timeline")
    final_bounds = bounds or bounds_for(primitives)
    canvas = Image.new("RGB", (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(canvas)
    line_width = 3 * SUPERSAMPLE
    for primitive in primitives[:visible_count]:
        color = PRIMITIVE_COLORS[primitive.kind] if semantic_color else INPUT_COLOR
        points = [_transform(point, final_bounds) for point in primitive_points(primitive)]
        if primitive.kind == "Point":
            radius = 5 * SUPERSAMPLE
            x, y = points[0]
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        elif primitive.construction:
            for first, second in _segments(points, 7 * SUPERSAMPLE, 5 * SUPERSAMPLE):
                draw.line((first, second), fill=color, width=line_width)
        else:
            draw.line(points, fill=color, width=line_width, joint="curve")
    canvas = canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return np.asarray(canvas)
