from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    COORDINATE_PANEL_TOP,
    FONT_SHA256,
    FONT_SIZE,
    GLOBE_CENTER_X,
    GLOBE_CENTER_Y,
    GLOBE_RADIUS,
    HEIGHT,
    NUM_FRAMES,
    RING_RADIUS,
    RING_RGB,
    RING_WIDTH,
    WIDTH,
)
from .source import Candidate, file_sha256


@dataclass(frozen=True)
class MarkerFrame:
    frame_index: int
    visible: bool
    center_x: int | None
    center_y: int | None
    quantization_error_px: float | None
    latitude_error_deg: float | None
    longitude_error_deg: float | None
    changed_ring_pixels: int
    changed_outside_ring_pixels: int


def central_longitude(frame_index: int) -> float:
    if not 0 <= frame_index < NUM_FRAMES:
        raise ValueError(f"Frame index out of range: {frame_index}")
    return -180.0 + (360.0 * frame_index / NUM_FRAMES)


def wrap_longitude(value: float) -> float:
    return ((value + 180.0) % 360.0) - 180.0


def project_coordinate(
    latitude: float, longitude: float, frame_index: int
) -> tuple[bool, float, float]:
    latitude_rad = math.radians(latitude)
    delta_rad = math.radians(wrap_longitude(longitude - central_longitude(frame_index)))
    visible = math.cos(delta_rad) > 0.0
    x = GLOBE_CENTER_X + GLOBE_RADIUS * math.cos(latitude_rad) * math.sin(delta_rad)
    y = GLOBE_CENTER_Y - GLOBE_RADIUS * math.sin(latitude_rad)
    return visible, x, y


def inverse_projection(x: float, y: float, frame_index: int) -> tuple[float, float]:
    normalized_x = (x - GLOBE_CENTER_X) / GLOBE_RADIUS
    normalized_y = (GLOBE_CENTER_Y - y) / GLOBE_RADIUS
    latitude = math.degrees(math.asin(max(-1.0, min(1.0, normalized_y))))
    cos_latitude = max(1e-12, math.cos(math.radians(latitude)))
    sin_delta = max(-1.0, min(1.0, normalized_x / cos_latitude))
    delta = math.degrees(math.asin(sin_delta))
    return latitude, wrap_longitude(central_longitude(frame_index) + delta)


class GlobeRenderer:
    def __init__(self, texture: Image.Image, font_path: Path):
        if file_sha256(font_path) != FONT_SHA256:
            raise ValueError("Roboto Mono font SHA-256 mismatch")
        self.texture = np.asarray(texture.convert("RGB"), dtype=np.uint8)
        self.texture_height, self.texture_width, _ = self.texture.shape
        self.font = ImageFont.truetype(str(font_path), FONT_SIZE)
        try:
            self.font.set_variation_by_axes([700])
        except (AttributeError, OSError):
            pass

        ys, xs = np.mgrid[
            GLOBE_CENTER_Y - GLOBE_RADIUS : GLOBE_CENTER_Y + GLOBE_RADIUS + 1,
            GLOBE_CENTER_X - GLOBE_RADIUS : GLOBE_CENTER_X + GLOBE_RADIUS + 1,
        ]
        nx = (xs - GLOBE_CENTER_X) / GLOBE_RADIUS
        ny = (GLOBE_CENTER_Y - ys) / GLOBE_RADIUS
        inside = nx * nx + ny * ny <= 1.0
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        latitude = np.arcsin(np.clip(ny, -1.0, 1.0))
        delta = np.arctan2(nx, nz)
        self._patch_y = ys
        self._patch_x = xs
        self._inside = inside
        self._latitude = latitude
        self._delta = delta
        self._shade = 0.62 + 0.38 * nz

    def _draw_panel(self, image: Image.Image, coordinate_text: str) -> None:
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            (28, COORDINATE_PANEL_TOP, WIDTH - 28, HEIGHT - 16),
            radius=10,
            fill=(9, 14, 23),
            outline=(51, 66, 88),
            width=2,
        )
        box = draw.textbbox((0, 0), coordinate_text, font=self.font)
        text_width = box[2] - box[0]
        text_height = box[3] - box[1]
        draw.text(
            (
                (WIDTH - text_width) / 2,
                COORDINATE_PANEL_TOP + (76 - text_height) / 2 - box[1],
            ),
            coordinate_text,
            font=self.font,
            fill=(250, 252, 255),
        )

    def input_frame(self, candidate: Candidate, frame_index: int) -> np.ndarray:
        background = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        center = math.radians(central_longitude(frame_index))
        longitude = center + self._delta
        texture_x = np.mod(
            ((longitude + math.pi) / (2.0 * math.pi)) * self.texture_width,
            self.texture_width,
        )
        texture_y = np.clip(
            ((math.pi / 2.0 - self._latitude) / math.pi) * (self.texture_height - 1),
            0,
            self.texture_height - 1,
        )
        texture_x_floor = np.floor(texture_x)
        x0 = texture_x_floor.astype(np.int64) % self.texture_width
        x1 = (x0 + 1) % self.texture_width
        y0 = np.floor(texture_y).astype(np.int64)
        y1 = np.minimum(y0 + 1, self.texture_height - 1)
        wx = (texture_x - texture_x_floor)[..., None]
        wy = (texture_y - y0)[..., None]
        flattened = self.texture.reshape(-1, 3)
        indices00 = y0 * self.texture_width + x0
        indices01 = y0 * self.texture_width + x1
        indices10 = y1 * self.texture_width + x0
        indices11 = y1 * self.texture_width + x1
        for indices in (indices00, indices01, indices10, indices11):
            if int(indices.min()) < 0 or int(indices.max()) >= flattened.shape[0]:
                raise ValueError(
                    "Texture interpolation index out of bounds: "
                    f"min={int(indices.min())} max={int(indices.max())} "
                    f"x0={int(x0.min())}:{int(x0.max())} "
                    f"x1={int(x1.min())}:{int(x1.max())} "
                    f"y0={int(y0.min())}:{int(y0.max())} "
                    f"y1={int(y1.min())}:{int(y1.max())}"
                )
        top_left = np.take(flattened, indices00, axis=0).astype(np.float32)
        top_right = np.take(flattened, indices01, axis=0).astype(np.float32)
        bottom_left = np.take(flattened, indices10, axis=0).astype(np.float32)
        bottom_right = np.take(flattened, indices11, axis=0).astype(np.float32)
        top = top_left * (1.0 - wx) + top_right * wx
        bottom = bottom_left * (1.0 - wx) + bottom_right * wx
        sampled = top * (1.0 - wy) + bottom * wy
        shaded = np.clip(sampled * self._shade[..., None], 0, 255).astype(np.uint8)
        patch = background[
            GLOBE_CENTER_Y - GLOBE_RADIUS : GLOBE_CENTER_Y + GLOBE_RADIUS + 1,
            GLOBE_CENTER_X - GLOBE_RADIUS : GLOBE_CENTER_X + GLOBE_RADIUS + 1,
        ]
        patch[self._inside] = shaded[self._inside]
        image = Image.fromarray(background)
        self._draw_panel(image, candidate.coordinate_text)
        return np.asarray(image, dtype=np.uint8).copy()

    @staticmethod
    def _ring_mask(center_x: int, center_y: int) -> np.ndarray:
        mask_image = Image.new("1", (WIDTH, HEIGHT), 0)
        draw = ImageDraw.Draw(mask_image)
        draw.ellipse(
            (
                center_x - RING_RADIUS,
                center_y - RING_RADIUS,
                center_x + RING_RADIUS,
                center_y + RING_RADIUS,
            ),
            outline=1,
            width=RING_WIDTH,
        )
        return np.asarray(mask_image, dtype=bool)

    def frame_pair(
        self, candidate: Candidate, frame_index: int
    ) -> tuple[np.ndarray, np.ndarray, MarkerFrame]:
        input_frame = self.input_frame(candidate, frame_index)
        target_frame = input_frame.copy()
        visible, projected_x, projected_y = project_coordinate(
            candidate.latitude, candidate.longitude, frame_index
        )
        center_x: int | None = None
        center_y: int | None = None
        quantization_error: float | None = None
        latitude_error: float | None = None
        longitude_error: float | None = None
        ring_mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        if visible:
            center_x = int(round(projected_x))
            center_y = int(round(projected_y))
            quantization_error = math.hypot(
                center_x - projected_x, center_y - projected_y
            )
            ring_mask = self._ring_mask(center_x, center_y)
            target_frame[ring_mask] = RING_RGB
            recovered_latitude, recovered_longitude = inverse_projection(
                projected_x, projected_y, frame_index
            )
            latitude_error = abs(recovered_latitude - candidate.latitude)
            longitude_error = abs(
                wrap_longitude(recovered_longitude - candidate.longitude)
            )
        changed = np.any(input_frame != target_frame, axis=2)
        changed_ring = int(np.count_nonzero(changed & ring_mask))
        changed_outside = int(np.count_nonzero(changed & ~ring_mask))
        marker = MarkerFrame(
            frame_index=frame_index,
            visible=visible,
            center_x=center_x,
            center_y=center_y,
            quantization_error_px=quantization_error,
            latitude_error_deg=latitude_error,
            longitude_error_deg=longitude_error,
            changed_ring_pixels=changed_ring,
            changed_outside_ring_pixels=changed_outside,
        )
        return input_frame, target_frame, marker

    def frames(
        self, candidate: Candidate
    ) -> Iterator[tuple[np.ndarray, np.ndarray, MarkerFrame]]:
        for frame_index in range(NUM_FRAMES):
            yield self.frame_pair(candidate, frame_index)


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
