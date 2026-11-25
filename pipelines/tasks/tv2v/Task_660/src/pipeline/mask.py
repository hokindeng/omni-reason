from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .config import (
    CURRENT_OUTLINE_COLOR_RGB,
    CURRENT_OUTLINE_WIDTH_PIXELS,
    HEIGHT,
    TRAIL_HISTORY_FRAMES,
    TRAIL_OLDEST_ALPHA,
    TRAIL_OLDEST_COLOR_RGB,
    TRAIL_RECENT_ALPHA,
    TRAIL_RECENT_COLOR_RGB,
    WIDTH,
)


@dataclass(frozen=True)
class TrailFrameStats:
    human_pixels: int
    trail_pixels: int
    outline_pixels: int
    oldest_visible_age: int
    total_pixels: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MotionTrailEligibility:
    has_human_pixels: bool
    has_outline_pixels: bool
    has_visible_trail_pixels: bool

    @property
    def eligible(self) -> bool:
        return (
            self.has_human_pixels
            and self.has_outline_pixels
            and self.has_visible_trail_pixels
        )

    @property
    def reason(self) -> str:
        if not self.has_human_pixels:
            return "no_human_pixels"
        if not self.has_outline_pixels:
            return "no_outline_pixels"
        if not self.has_visible_trail_pixels:
            return "no_visible_trail_pixels"
        return "eligible"


def _load_image(path: Path, mode: str) -> np.ndarray:
    with Image.open(path) as image:
        image.load()
        if image.size != (WIDTH, HEIGHT):
            raise ValueError(
                f"{path} must be {WIDTH}x{HEIGHT}, got {image.width}x{image.height}"
            )
        if image.mode != mode:
            image = image.convert(mode)
        return np.asarray(image).copy()


def load_rgb(path: Path) -> np.ndarray:
    return _load_image(path, "RGB")


def load_instance(path: Path) -> np.ndarray:
    return _load_image(path, "RGB")


def human_mask(instance_rgb: np.ndarray) -> np.ndarray:
    if instance_rgb.shape != (HEIGHT, WIDTH, 3) or instance_rgb.dtype != np.uint8:
        raise ValueError("Instance frame must be uint8 RGB with canonical geometry")
    # PHAV instance segmentation reserves black for non-person background and
    # assigns a non-black identifier color to every visible person. Taking the
    # union of non-black instance IDs avoids semantic-class palette collisions.
    return np.any(instance_rgb != 0, axis=2)


def motion_trail_eligibility(instance_paths: Sequence[Path]) -> MotionTrailEligibility:
    """Check the raw-mask conditions required by the render contract."""
    previous_humans: deque[np.ndarray] = deque(maxlen=TRAIL_HISTORY_FRAMES)
    has_human_pixels = False
    has_outline_pixels = False
    has_visible_trail_pixels = False
    for path in instance_paths:
        current_human = human_mask(load_instance(path))
        has_human_pixels |= bool(np.any(current_human))
        if not has_outline_pixels and np.any(current_human):
            outline = (
                dilate(current_human, CURRENT_OUTLINE_WIDTH_PIXELS) & ~current_human
            )
            has_outline_pixels = bool(np.any(outline))
        if previous_humans and not has_visible_trail_pixels:
            historical = np.zeros_like(current_human)
            for previous in previous_humans:
                historical |= previous
            has_visible_trail_pixels = bool(np.any(historical & ~current_human))
        previous_humans.append(current_human)
        if has_human_pixels and has_outline_pixels and has_visible_trail_pixels:
            break
    return MotionTrailEligibility(
        has_human_pixels=has_human_pixels,
        has_outline_pixels=has_outline_pixels,
        has_visible_trail_pixels=has_visible_trail_pixels,
    )


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if mask.shape != (HEIGHT, WIDTH) or mask.dtype != np.bool_:
        raise ValueError("Mask must be canonical boolean geometry")
    if radius < 0:
        raise ValueError("Dilation radius must be non-negative")
    if radius == 0:
        return mask.copy()
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    expanded = np.zeros_like(mask)
    for offset_y in range(2 * radius + 1):
        for offset_x in range(2 * radius + 1):
            expanded |= padded[
                offset_y : offset_y + HEIGHT,
                offset_x : offset_x + WIDTH,
            ]
    return expanded


def trail_style(age: int) -> tuple[np.ndarray, float]:
    if age < 1 or age > TRAIL_HISTORY_FRAMES:
        raise ValueError(
            f"Trail age must be in [1, {TRAIL_HISTORY_FRAMES}], got {age}"
        )
    fraction = (age - 1) / max(TRAIL_HISTORY_FRAMES - 1, 1)
    recent = np.asarray(TRAIL_RECENT_COLOR_RGB, dtype=np.float64)
    oldest = np.asarray(TRAIL_OLDEST_COLOR_RGB, dtype=np.float64)
    color = np.rint(recent * (1.0 - fraction) + oldest * fraction).astype(
        np.uint8
    )
    alpha = TRAIL_RECENT_ALPHA * (1.0 - fraction) + TRAIL_OLDEST_ALPHA * fraction
    return color, float(alpha)


def render_motion_trail(
    rgb: np.ndarray,
    current_human: np.ndarray,
    previous_humans: Sequence[np.ndarray],
) -> tuple[np.ndarray, TrailFrameStats]:
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB frame must be uint8 with canonical geometry")
    if current_human.shape != (HEIGHT, WIDTH) or current_human.dtype != np.bool_:
        raise ValueError("Current human mask must be canonical boolean geometry")
    if len(previous_humans) > TRAIL_HISTORY_FRAMES:
        raise ValueError("Too many history masks")
    for mask in previous_humans:
        if mask.shape != (HEIGHT, WIDTH) or mask.dtype != np.bool_:
            raise ValueError("History masks must use canonical boolean geometry")

    # Age 1 is the immediately preceding frame. The first age assigned to a
    # pixel wins, so overlapping history always uses the newest visible age.
    age_map = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    for age, mask in enumerate(reversed(previous_humans), start=1):
        available = mask & (age_map == 0)
        age_map[available] = age
    age_map[current_human] = 0

    target = rgb.astype(np.float64)
    for age in range(1, len(previous_humans) + 1):
        visible = age_map == age
        if not np.any(visible):
            continue
        color, alpha = trail_style(age)
        target[visible] = np.rint(
            target[visible] * (1.0 - alpha) + color.astype(np.float64) * alpha
        )

    outline = dilate(current_human, CURRENT_OUTLINE_WIDTH_PIXELS) & ~current_human
    target[outline] = np.asarray(CURRENT_OUTLINE_COLOR_RGB, dtype=np.float64)
    trail_pixels = int(np.count_nonzero(age_map))
    oldest_visible_age = int(age_map.max()) if trail_pixels else 0
    return np.clip(target, 0, 255).astype(np.uint8), TrailFrameStats(
        human_pixels=int(np.count_nonzero(current_human)),
        trail_pixels=trail_pixels,
        outline_pixels=int(np.count_nonzero(outline)),
        oldest_visible_age=oldest_visible_age,
        total_pixels=int(current_human.size),
    )
