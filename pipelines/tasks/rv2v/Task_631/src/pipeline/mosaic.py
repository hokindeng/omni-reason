"""Deterministic seven-camera AV2 mosaic at the repository's 720p ceiling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MOSAIC_WIDTH = 1920
MOSAIC_HEIGHT = 1080

# Front views receive the larger top row. Remaining views follow the vehicle
# perimeter from left side through the rear to right side.
BASE_WIDTH = 1280
BASE_HEIGHT = 720
LAYOUT = (
    ("ring_front_left", 0, 0, 426, 360),
    ("ring_front_center", 426, 0, 428, 360),
    ("ring_front_right", 854, 0, 426, 360),
    ("ring_side_left", 0, 360, 320, 360),
    ("ring_rear_left", 320, 360, 320, 360),
    ("ring_rear_right", 640, 360, 320, 360),
    ("ring_side_right", 960, 360, 320, 360),
)
CAMERAS = tuple(item[0] for item in LAYOUT)


def _contain(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, tuple[int, int]]:
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    return resized, ((width - resized_width) // 2, (height - resized_height) // 2)


def render_mosaic(
    images: dict[str, Path],
    *,
    output_width: int = MOSAIC_WIDTH,
    output_height: int = MOSAIC_HEIGHT,
) -> np.ndarray:
    if set(images) != set(CAMERAS):
        raise ValueError(f"seven-camera input differs: {sorted(images)}")
    if output_width * BASE_HEIGHT != output_height * BASE_WIDTH:
        raise ValueError("seven-camera mosaic must retain a 16:9 aspect ratio")
    scale = output_width / BASE_WIDTH
    canvas = np.full((output_height, output_width, 3), (8, 10, 12), dtype=np.uint8)
    for camera, base_x, base_y, base_width, base_height in LAYOUT:
        x = round(base_x * scale)
        y = round(base_y * scale)
        width = round(base_width * scale)
        height = round(base_height * scale)
        image = cv2.imread(str(images[camera]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"unreadable source image: {images[camera]}")
        resized, (offset_x, offset_y) = _contain(image, width, height)
        rh, rw = resized.shape[:2]
        canvas[y + offset_y : y + offset_y + rh, x + offset_x : x + offset_x + rw] = resized
        cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), (65, 75, 84), 1)
        label = camera.removeprefix("ring_").replace("_", " ").upper()
        margin = max(8, round(8 * scale))
        label_width = max(11, round(11 * scale)) * len(label)
        cv2.rectangle(
            canvas,
            (x + margin, y + margin),
            (x + margin + label_width, y + round(34 * scale)),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x + round(14 * scale), y + round(27 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48 * scale,
            (245, 245, 245),
            max(1, round(scale)),
            cv2.LINE_AA,
        )
    return canvas
