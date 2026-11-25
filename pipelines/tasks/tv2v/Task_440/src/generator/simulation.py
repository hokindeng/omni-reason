"""Analytical deformation field and finite-difference strain truth."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from . import config

Point = tuple[float, float]
Grid = tuple[tuple[Point, ...], ...]


@dataclass(frozen=True)
class FrameTruth:
    frame_index: int
    load_fraction: float
    grid: Grid
    cell_strain: tuple[tuple[float, ...], ...]
    maximum_strain: float
    mean_strain: float

    def summary(self) -> dict[str, object]:
        return {
            "frame_index": self.frame_index,
            "load_fraction": round(self.load_fraction, 8),
            "maximum_strain": round(self.maximum_strain, 8),
            "mean_strain": round(self.mean_strain, 8),
        }


def reference_grid() -> Grid:
    return tuple(
        tuple(
            (
                -1.0 + 2.0 * column / (config.GRID_COLUMNS - 1),
                -0.68 + 1.36 * row / (config.GRID_ROWS - 1),
            )
            for column in range(config.GRID_COLUMNS)
        )
        for row in range(config.GRID_ROWS)
    )


def load_fraction(frame_index: int) -> float:
    if not 0 <= frame_index < config.NUM_FRAMES:
        raise ValueError("frame index out of bounds")
    if frame_index <= 30:
        phase = frame_index / 30.0
        return math.sin(phase * math.pi * 0.5) ** 2
    release = (frame_index - 30) / (config.NUM_FRAMES - 1 - 30)
    return 1.0 - 0.18 * (release**2)


def _displace(point: Point, candidate: config.Candidate, fraction: float) -> Point:
    x, y = point
    amplitude = candidate.intensity_value * candidate.stiffness_scale * fraction
    if candidate.load_type == "tension":
        ux = amplitude * x * (0.58 + 0.42 * y * y)
        uy = -candidate.poisson_ratio * amplitude * y * (1.0 - 0.22 * x * x)
    elif candidate.load_type == "compression":
        ux = -amplitude * x * (0.62 + 0.38 * y * y)
        uy = candidate.poisson_ratio * amplitude * y * (1.0 - 0.18 * x * x)
    elif candidate.load_type == "shear":
        ux = amplitude * y * (0.76 + 0.24 * math.cos(math.pi * x))
        uy = 0.11 * amplitude * math.sin(math.pi * x) * (1.0 - y * y)
    else:
        dx = x - candidate.indenter_x
        dy = y + 0.50
        weight = math.exp(-(dx * dx + 1.7 * dy * dy) / 0.22)
        ux = -0.16 * amplitude * dx * weight
        uy = 1.20 * amplitude * weight
    return (x + ux, y + uy)


def _cell_strain(reference: Grid, deformed: Grid, row: int, column: int) -> float:
    r00, r10, r01 = (
        reference[row][column],
        reference[row][column + 1],
        reference[row + 1][column],
    )
    d00, d10, d01 = (
        deformed[row][column],
        deformed[row][column + 1],
        deformed[row + 1][column],
    )
    dx = r10[0] - r00[0]
    dy = r01[1] - r00[1]
    f00 = (d10[0] - d00[0]) / dx
    f10 = (d10[1] - d00[1]) / dx
    f01 = (d01[0] - d00[0]) / dy
    f11 = (d01[1] - d00[1]) / dy
    exx = 0.5 * (f00 * f00 + f10 * f10 - 1.0)
    eyy = 0.5 * (f01 * f01 + f11 * f11 - 1.0)
    exy = 0.5 * (f00 * f01 + f10 * f11)
    return math.sqrt(exx * exx + eyy * eyy + 2.0 * exy * exy)


def frame_truth(candidate: config.Candidate, frame_index: int) -> FrameTruth:
    reference = reference_grid()
    fraction = load_fraction(frame_index)
    deformed = tuple(
        tuple(_displace(point, candidate, fraction) for point in row)
        for row in reference
    )
    cells = tuple(
        tuple(
            _cell_strain(reference, deformed, row, column)
            for column in range(config.GRID_COLUMNS - 1)
        )
        for row in range(config.GRID_ROWS - 1)
    )
    flat = [value for row in cells for value in row]
    return FrameTruth(
        frame_index=frame_index,
        load_fraction=fraction,
        grid=deformed,
        cell_strain=cells,
        maximum_strain=max(flat),
        mean_strain=sum(flat) / len(flat),
    )


def trajectory(candidate: config.Candidate) -> tuple[FrameTruth, ...]:
    result = tuple(frame_truth(candidate, index) for index in range(config.NUM_FRAMES))
    if result[0].maximum_strain > 1e-12:
        raise ValueError("undeformed first frame must have zero strain")
    if result[30].maximum_strain <= result[12].maximum_strain:
        raise ValueError("peak-load strain must exceed the rising-load strain")
    return result


def trajectory_digest(frames: tuple[FrameTruth, ...]) -> str:
    payload = [frame.summary() for frame in frames]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
