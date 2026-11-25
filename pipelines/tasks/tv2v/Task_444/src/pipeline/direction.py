"""Decode RefVideo-6M's white-on-black light-direction arrows into text."""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass

from PIL import Image

from .config import DIRECTION_PARSER, PROMPT_POLICY


@dataclass(frozen=True)
class Direction:
    angle_degrees: float
    descriptor: str
    width: int
    height: int
    analysis_width: int
    analysis_height: int
    foreground_pixels: int
    foreground_fraction: float
    axis_anisotropy: float
    centroid_axis_offset: float
    parser: str = DIRECTION_PARSER

    def as_dict(self) -> dict[str, object]:
        return {
            "parser": self.parser,
            "coordinate_convention": (
                "degrees-clockwise-from-screen-right; screen-down-is-90"
            ),
            "angle_degrees": self.angle_degrees,
            "descriptor": self.descriptor,
            "reference_width": self.width,
            "reference_height": self.height,
            "analysis_width": self.analysis_width,
            "analysis_height": self.analysis_height,
            "foreground_pixels": self.foreground_pixels,
            "foreground_fraction": self.foreground_fraction,
            "axis_anisotropy": self.axis_anisotropy,
            "centroid_axis_offset": self.centroid_axis_offset,
        }


_DIRECTION_NAMES = (
    "screen-right",
    "screen-down-right",
    "screen-down",
    "screen-down-left",
    "screen-left",
    "screen-up-left",
    "screen-up",
    "screen-up-right",
)


def _descriptor(angle_degrees: float) -> str:
    return _DIRECTION_NAMES[int((angle_degrees + 22.5) // 45.0) % 8]


def parse_direction(reference_bytes: bytes) -> Direction:
    """Infer arrow-tip direction from line axis and arrowhead area asymmetry.

    The source images are high-contrast white arrows on black backgrounds. The
    arrowhead adds foreground mass toward the tip, which resolves the sign of
    the principal line axis without relying on filename or prompt text.
    """

    if not reference_bytes:
        raise ValueError("direction reference is empty")
    try:
        image = Image.open(io.BytesIO(reference_bytes)).convert("L")
        image.load()
    except Exception as error:
        raise ValueError("direction reference is not a readable image") from error
    width, height = image.size
    if min(width, height) < 128 or max(width, height) > 4096:
        raise ValueError(f"unexpected direction-reference geometry: {width}x{height}")
    analysis = image.copy()
    analysis.thumbnail((320, 320), Image.Resampling.BOX)
    analysis_width, analysis_height = analysis.size
    points: list[tuple[float, float]] = []
    background_sum = 0
    background_count = 0
    for index, value in enumerate(analysis.tobytes()):
        if value >= 200:
            points.append(
                (float(index % analysis_width), float(index // analysis_width))
            )
        elif value <= 50:
            background_sum += value
            background_count += 1
    count = len(points)
    fraction = count / float(analysis_width * analysis_height)
    if count < 40 or not 0.0002 <= fraction <= 0.08:
        raise ValueError("direction reference lacks a plausible white arrow")
    if background_count == 0 or background_sum / background_count > 12.0:
        raise ValueError("direction reference background is not sufficiently black")

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    box_x = (min(xs) + max(xs)) / 2.0
    box_y = (min(ys) + max(ys)) / 2.0
    offset_x = mean_x - box_x
    offset_y = mean_y - box_y

    cov_xx = sum((x - mean_x) ** 2 for x in xs) / count
    cov_yy = sum((y - mean_y) ** 2 for y in ys) / count
    cov_xy = sum((x - mean_x) * (y - mean_y) for x, y in points) / count
    trace = cov_xx + cov_yy
    radius = math.hypot(cov_xx - cov_yy, 2.0 * cov_xy)
    major = (trace + radius) / 2.0
    minor = max((trace - radius) / 2.0, 1e-9)
    anisotropy = major / minor
    if anisotropy < 2.0:
        raise ValueError("direction reference is not sufficiently arrow-like")

    axis_angle = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
    axis_x, axis_y = math.cos(axis_angle), math.sin(axis_angle)
    signed_offset = offset_x * axis_x + offset_y * axis_y
    scale = math.sqrt(major)
    normalized_offset = abs(signed_offset) / max(scale, 1e-9)
    if normalized_offset < 0.025:
        raise ValueError("direction-reference arrowhead sign is ambiguous")
    if signed_offset < 0:
        axis_x, axis_y = -axis_x, -axis_y
    angle = round(math.degrees(math.atan2(axis_y, axis_x)) % 360.0, 1) % 360.0
    return Direction(
        angle_degrees=angle,
        descriptor=_descriptor(angle),
        width=width,
        height=height,
        analysis_width=analysis_width,
        analysis_height=analysis_height,
        foreground_pixels=count,
        foreground_fraction=round(fraction, 8),
        axis_anisotropy=round(anisotropy, 6),
        centroid_axis_offset=round(normalized_offset, 6),
    )


def normalize_instruction(raw_instruction: str, direction: Direction) -> str:
    if not isinstance(raw_instruction, str):
        raise TypeError("source instruction must be text")
    instruction = raw_instruction.strip()
    if not instruction or not instruction.casefold().startswith("relight "):
        raise ValueError("Task 444 accepts only explicit source Relight instructions")
    if any(character in instruction for character in ("\n", "\r", "\x00")):
        raise ValueError("source instruction must be one line")
    if instruction[-1] not in ".!?":
        instruction += "."
    return (
        f"{instruction} Set the light-source direction toward "
        f"{direction.descriptor} ({direction.angle_degrees:.1f} degrees clockwise "
        "from screen-right in image coordinates; screen-down is 90.0 degrees)."
    )


def reference_sha256(reference_bytes: bytes) -> str:
    return hashlib.sha256(reference_bytes).hexdigest()


__all__ = [
    "PROMPT_POLICY",
    "Direction",
    "normalize_instruction",
    "parse_direction",
    "reference_sha256",
]
