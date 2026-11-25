from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .config import (
    ABSENCE_FINAL_HOLD_MODE,
    ABSENCE_PRE_SMOOTH_FILL_MODE,
    BBOX_TO_CROP_SIDE_MULTIPLIER,
    CROP_GUIDE_MIN_STROKE_PIXELS,
    CROP_GUIDE_RGB,
    CROP_GUIDE_SHADOW_EXTRA_PIXELS,
    CROP_GUIDE_SHADOW_RGB,
    CROP_GUIDE_STROKE_SHORT_SIDE_FRACTION,
    GAUSSIAN_BOUNDARY_MODE,
    GAUSSIAN_TRUNCATE_SIGMA,
    MAX_CROP_SIDE_FRACTION,
    MAX_TARGET_UPSCALE_FACTOR,
    MIN_CROP_SIDE_FRACTION,
    RESIZE_FILTER,
    SMOOTH_SIGMA_FRAMES,
    SUBJECT_CENTER_TOLERANCE_SIDE_FRACTION,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    TRAJECTORY_DIGEST_ROUND_DECIMALS,
)


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2.0

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2.0


@dataclass(frozen=True)
class CropWindow:
    center_x: float
    center_y: float
    side: float

    @property
    def left(self) -> float:
        return self.center_x - self.side / 2.0

    @property
    def top(self) -> float:
        return self.center_y - self.side / 2.0

    @property
    def right(self) -> float:
        return self.center_x + self.side / 2.0

    @property
    def bottom(self) -> float:
        return self.center_y + self.side / 2.0


@dataclass(frozen=True)
class SubjectFramingMetrics:
    present_frames: int
    uncontainable_frames: int
    subject_outside_crop_frames: int
    max_subject_center_offset_half_side: float
    max_crop_center_step_pixels: float
    max_crop_center_step_short_side_fraction: float
    max_crop_center_step_crop_side_fraction: float
    max_crop_side_step_pixels: float
    max_crop_side_step_crop_side_fraction: float


def minimum_crop_side(*, frame_width: int, frame_height: int) -> float:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame geometry must be positive")
    if MAX_TARGET_UPSCALE_FACTOR <= 0:
        raise ValueError("maximum target upscale factor must be positive")
    frame_short_side = float(min(frame_width, frame_height))
    fraction_floor = MIN_CROP_SIDE_FRACTION * frame_short_side
    quality_floor = min(
        frame_short_side,
        max(TARGET_WIDTH, TARGET_HEIGHT) / MAX_TARGET_UPSCALE_FACTOR,
    )
    return max(fraction_floor, quality_floor)


def _visible_box_bounds(
    box: Box, frame_width: int, frame_height: int
) -> tuple[float, float, float, float]:
    return (
        min(max(float(box.x), 0.0), float(frame_width)),
        min(max(float(box.y), 0.0), float(frame_height)),
        min(max(float(box.x + box.width), 0.0), float(frame_width)),
        min(max(float(box.y + box.height), 0.0), float(frame_height)),
    )


def _project(value: float, lower: float, upper: float) -> float | None:
    if lower > upper + 1e-7:
        return None
    return min(max(value, lower), upper)


def _constrain_visible_window(
    base: CropWindow,
    box: Box,
    *,
    frame_width: int,
    frame_height: int,
) -> CropWindow:
    left, top, right, bottom = _visible_box_bounds(box, frame_width, frame_height)
    visible_width = right - left
    visible_height = bottom - top
    maximum_side = float(min(frame_width, frame_height))
    side = min(
        maximum_side,
        max(
            base.side,
            BBOX_TO_CROP_SIDE_MULTIPLIER * visible_width,
            BBOX_TO_CROP_SIDE_MULTIPLIER * visible_height,
        ),
    )
    half = side / 2.0

    def axis(
        base_center: float,
        subject_center: float,
        subject_low: float,
        subject_high: float,
        frame_size: float,
    ) -> float:
        frame_low = half
        frame_high = frame_size - half
        contain_low = subject_high - half
        contain_high = subject_low + half
        center_delta = SUBJECT_CENTER_TOLERANCE_SIDE_FRACTION * side
        preferred_low = subject_center - center_delta
        preferred_high = subject_center + center_delta
        projected = _project(
            base_center,
            max(frame_low, contain_low, preferred_low),
            min(frame_high, contain_high, preferred_high),
        )
        if projected is not None:
            return projected
        projected = _project(
            base_center,
            max(frame_low, contain_low),
            min(frame_high, contain_high),
        )
        if projected is not None:
            return projected
        return min(max(subject_center, frame_low), frame_high)

    visible_center_x = (left + right) / 2.0
    visible_center_y = (top + bottom) / 2.0
    return CropWindow(
        center_x=axis(
            base.center_x,
            visible_center_x,
            left,
            right,
            float(frame_width),
        ),
        center_y=axis(
            base.center_y,
            visible_center_y,
            top,
            bottom,
            float(frame_height),
        ),
        side=side,
    )


def _gaussian_kernel(sigma: float, truncate: float) -> np.ndarray:
    if sigma <= 0 or truncate <= 0:
        raise ValueError("Gaussian sigma and truncate must be positive")
    radius = int(math.ceil(sigma * truncate))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * np.square(offsets / sigma))
    return weights / weights.sum()


def _smooth(values: np.ndarray) -> np.ndarray:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("trajectory component must be a non-empty 1D array")
    if GAUSSIAN_BOUNDARY_MODE != "nearest":
        raise ValueError("unsupported Gaussian boundary mode")
    kernel = _gaussian_kernel(SMOOTH_SIGMA_FRAMES, GAUSSIAN_TRUNCATE_SIGMA)
    radius = (kernel.size - 1) // 2
    padded = np.pad(values.astype(np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _fill_absence(raw: np.ndarray, present: np.ndarray) -> np.ndarray:
    if ABSENCE_PRE_SMOOTH_FILL_MODE != "previous-valid; leading-first-following-valid":
        raise ValueError("unsupported pre-smoothing absence fill mode")
    valid_indices = np.flatnonzero(present)
    if valid_indices.size == 0:
        raise ValueError("sequence has no valid present-frame bbox")
    result = raw.astype(np.float64, copy=True)
    first = int(valid_indices[0])
    result[:first] = result[first]
    previous = result[first]
    for index in range(first, result.size):
        if present[index]:
            previous = result[index]
        else:
            result[index] = previous
    return result


def derive_crop_trajectory(
    boxes: Sequence[Box],
    absence: Sequence[int],
    *,
    frame_width: int,
    frame_height: int,
) -> tuple[CropWindow, ...]:
    if len(boxes) != len(absence) or not boxes:
        raise ValueError("bbox and absence arrays must be non-empty and aligned")
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame geometry must be positive")

    present = np.array(
        [
            flag == 0
            and math.isfinite(box.x)
            and math.isfinite(box.y)
            and math.isfinite(box.width)
            and math.isfinite(box.height)
            and box.width > 0
            and box.height > 0
            for box, flag in zip(boxes, absence, strict=True)
        ],
        dtype=np.bool_,
    )
    visible_bounds = [
        _visible_box_bounds(box, frame_width, frame_height) for box in boxes
    ]
    raw_x = np.array(
        [(left + right) / 2.0 for left, _, right, _ in visible_bounds],
        dtype=np.float64,
    )
    raw_y = np.array(
        [(top + bottom) / 2.0 for _, top, _, bottom in visible_bounds],
        dtype=np.float64,
    )
    raw_side = np.array(
        [
            BBOX_TO_CROP_SIDE_MULTIPLIER * max(right - left, bottom - top)
            for left, top, right, bottom in visible_bounds
        ],
        dtype=np.float64,
    )

    smooth_x = _smooth(_fill_absence(raw_x, present))
    smooth_y = _smooth(_fill_absence(raw_y, present))
    smooth_side = _smooth(_fill_absence(raw_side, present))

    frame_short_side = float(min(frame_width, frame_height))
    minimum_side = minimum_crop_side(
        frame_width=frame_width,
        frame_height=frame_height,
    )
    maximum_side = MAX_CROP_SIDE_FRACTION * frame_short_side
    smooth_side = np.clip(smooth_side, minimum_side, maximum_side)

    visible_windows: list[CropWindow] = []
    for index, (center_x, center_y, side) in enumerate(
        zip(smooth_x, smooth_y, smooth_side, strict=True)
    ):
        half = float(side) / 2.0
        clamped_x = min(max(float(center_x), half), frame_width - half)
        clamped_y = min(max(float(center_y), half), frame_height - half)
        base = CropWindow(clamped_x, clamped_y, float(side))
        visible_windows.append(
            _constrain_visible_window(
                base,
                boxes[index],
                frame_width=frame_width,
                frame_height=frame_height,
            )
            if present[index]
            else base
        )

    final_windows = list(visible_windows)
    if ABSENCE_FINAL_HOLD_MODE != (
        "previous-valid-final-window; leading-first-valid-window"
    ):
        raise ValueError("unsupported final absence hold mode")
    first_present = int(np.flatnonzero(present)[0])
    first_window = visible_windows[first_present]
    for index in range(first_present):
        final_windows[index] = first_window
    previous_valid = first_window
    for index in range(first_present, len(final_windows)):
        if present[index]:
            previous_valid = visible_windows[index]
            final_windows[index] = previous_valid
        else:
            final_windows[index] = previous_valid

    for window in final_windows:
        tolerance = 1e-7
        if (
            window.left < -tolerance
            or window.top < -tolerance
            or window.right > frame_width + tolerance
            or window.bottom > frame_height + tolerance
        ):
            raise AssertionError("derived crop window escapes the source frame")
    framing = subject_framing_metrics(
        boxes,
        absence,
        final_windows,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    if framing.subject_outside_crop_frames != framing.uncontainable_frames:
        raise AssertionError(
            "containable visible bbox escaped the constrained crop trajectory"
        )
    return tuple(final_windows)


def subject_framing_metrics(
    boxes: Sequence[Box],
    absence: Sequence[int],
    windows: Sequence[CropWindow],
    *,
    frame_width: int,
    frame_height: int,
) -> SubjectFramingMetrics:
    if len(boxes) != len(absence) or len(boxes) != len(windows) or not boxes:
        raise ValueError("bbox, absence, and crop arrays must be non-empty and aligned")
    frame_short_side = float(min(frame_width, frame_height))
    present_frames = 0
    uncontainable_frames = 0
    outside_frames = 0
    max_center_offset = 0.0
    for box, absent, window in zip(boxes, absence, windows, strict=True):
        if absent:
            continue
        present_frames += 1
        left, top, right, bottom = _visible_box_bounds(box, frame_width, frame_height)
        if max(right - left, bottom - top) > frame_short_side + 1e-7:
            uncontainable_frames += 1
        if (
            left < window.left - 1e-7
            or top < window.top - 1e-7
            or right > window.right + 1e-7
            or bottom > window.bottom + 1e-7
        ):
            outside_frames += 1
        visible_center_x = (left + right) / 2.0
        visible_center_y = (top + bottom) / 2.0
        max_center_offset = max(
            max_center_offset,
            max(
                abs(visible_center_x - window.center_x),
                abs(visible_center_y - window.center_y),
            )
            / (window.side / 2.0),
        )

    max_center_step = 0.0
    max_center_step_short_fraction = 0.0
    max_center_step_side_fraction = 0.0
    max_side_step = 0.0
    max_side_step_fraction = 0.0
    for previous, current in zip(windows[:-1], windows[1:], strict=True):
        center_step = math.hypot(
            current.center_x - previous.center_x,
            current.center_y - previous.center_y,
        )
        side_step = abs(current.side - previous.side)
        reference_side = min(previous.side, current.side)
        max_center_step = max(max_center_step, center_step)
        max_center_step_short_fraction = max(
            max_center_step_short_fraction, center_step / frame_short_side
        )
        max_center_step_side_fraction = max(
            max_center_step_side_fraction, center_step / reference_side
        )
        max_side_step = max(max_side_step, side_step)
        max_side_step_fraction = max(max_side_step_fraction, side_step / reference_side)
    return SubjectFramingMetrics(
        present_frames=present_frames,
        uncontainable_frames=uncontainable_frames,
        subject_outside_crop_frames=outside_frames,
        max_subject_center_offset_half_side=max_center_offset,
        max_crop_center_step_pixels=max_center_step,
        max_crop_center_step_short_side_fraction=(max_center_step_short_fraction),
        max_crop_center_step_crop_side_fraction=max_center_step_side_fraction,
        max_crop_side_step_pixels=max_side_step,
        max_crop_side_step_crop_side_fraction=max_side_step_fraction,
    )


def canonical_trajectory_payload(
    windows: Sequence[CropWindow],
) -> list[dict[str, float]]:
    return [
        {
            key: round(float(value), TRAJECTORY_DIGEST_ROUND_DECIMALS)
            for key, value in asdict(window).items()
        }
        for window in windows
    ]


def trajectory_sha256(windows: Sequence[CropWindow]) -> str:
    payload = json.dumps(
        canonical_trajectory_payload(windows),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def scale_factor_summary(windows: Sequence[CropWindow]) -> dict[str, float]:
    if not windows:
        raise ValueError("crop window list is empty")
    values = np.array(
        [TARGET_WIDTH / window.side for window in windows], dtype=np.float64
    )
    return {
        "min": round(float(values.min()), 9),
        "max": round(float(values.max()), 9),
        "mean": round(float(values.mean()), 9),
    }


def crop_and_resize(image: Image.Image, window: CropWindow) -> Image.Image:
    if RESIZE_FILTER != "bicubic":
        raise ValueError("unsupported resize filter")
    if image.mode != "RGB":
        image = image.convert("RGB")
    if (
        window.left < -1e-7
        or window.top < -1e-7
        or window.right > image.width + 1e-7
        or window.bottom > image.height + 1e-7
    ):
        raise ValueError("crop window is outside the source image")
    return image.resize(
        (TARGET_WIDTH, TARGET_HEIGHT),
        resample=Image.Resampling.BICUBIC,
        box=(window.left, window.top, window.right, window.bottom),
        reducing_gap=None,
    )


def add_crop_guide(image: Image.Image, window: CropWindow) -> Image.Image:
    if image.mode != "RGB":
        image = image.convert("RGB")
    if (
        window.left < -1e-7
        or window.top < -1e-7
        or window.right > image.width + 1e-7
        or window.bottom > image.height + 1e-7
    ):
        raise ValueError("crop guide window is outside the source image")
    rendered = image.copy()
    left = min(max(math.floor(window.left), 0), image.width - 1)
    top = min(max(math.floor(window.top), 0), image.height - 1)
    right = min(max(math.ceil(window.right) - 1, left), image.width - 1)
    bottom = min(max(math.ceil(window.bottom) - 1, top), image.height - 1)
    stroke = max(
        CROP_GUIDE_MIN_STROKE_PIXELS,
        int(
            round(
                min(image.width, image.height) * CROP_GUIDE_STROKE_SHORT_SIDE_FRACTION
            )
        ),
    )
    draw = ImageDraw.Draw(rendered)
    draw.rectangle(
        (left, top, right, bottom),
        outline=CROP_GUIDE_SHADOW_RGB,
        width=stroke + CROP_GUIDE_SHADOW_EXTRA_PIXELS,
    )
    draw.rectangle(
        (left, top, right, bottom),
        outline=CROP_GUIDE_RGB,
        width=stroke,
    )
    return rendered
