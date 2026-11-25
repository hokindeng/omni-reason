from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import imageio.v2 as imageio
import numpy as np
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from PIL import Image, ImageDraw

from .config import FPS, HEIGHT, WIDTH
from .source import Snapshot


BACKGROUND = (247, 249, 252)
ADSORBATE_OUTLINE = (0, 166, 214)
SCENE_BOUNDS = (80, 90, 560, 585)


def _rotation() -> np.ndarray:
    azimuth = math.radians(-58.0)
    elevation = math.radians(23.0)
    rotate_z = np.asarray(
        [
            [math.cos(azimuth), -math.sin(azimuth), 0.0],
            [math.sin(azimuth), math.cos(azimuth), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotate_x = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(elevation), -math.sin(elevation)],
            [0.0, math.sin(elevation), math.cos(elevation)],
        ]
    )
    return rotate_x @ rotate_z


def scene_geometry(snapshots: Sequence[Snapshot]) -> tuple[np.ndarray, float]:
    stacked = np.stack([snapshot.positions for snapshot in snapshots])
    rotation = _rotation()
    rotated_absolute = stacked @ rotation.T
    rotated_center = (
        rotated_absolute.min(axis=(0, 1)) + rotated_absolute.max(axis=(0, 1))
    ) / 2.0
    center = rotated_center @ rotation
    rotated = (stacked - center) @ rotation.T

    numbers = np.asarray([atomic_numbers[symbol] for symbol in snapshots[0].symbols])
    radii = covalent_radii[numbers] * 0.52
    half_extent_x = float(np.max(np.abs(rotated[:, :, 0]) + radii[None, :]))
    half_extent_y = float(np.max(np.abs(rotated[:, :, 1]) + radii[None, :]))
    span = max(2.0 * max(half_extent_x, half_extent_y), 1.0) * 1.15
    return center, span


def _project(positions: np.ndarray, center: np.ndarray, span: float) -> np.ndarray:
    rotated = (positions - center) @ _rotation().T
    scale = 500.0 / span
    projected = np.empty_like(rotated)
    projected[:, 0] = WIDTH / 2 + rotated[:, 0] * scale
    projected[:, 1] = 345 - rotated[:, 1] * scale
    projected[:, 2] = rotated[:, 2]
    return projected


def render_frame(
    snapshot: Snapshot,
    *,
    center: np.ndarray,
    span: float,
) -> np.ndarray:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    projected = _project(snapshot.positions, center, span)
    numbers = np.asarray([atomic_numbers[symbol] for symbol in snapshot.symbols])
    colors = np.rint(jmol_colors[numbers] * 255).astype(int)
    scale = 500.0 / span
    pixel_radii = np.maximum(
        3,
        np.rint(covalent_radii[numbers] * scale * 0.52).astype(int),
    )
    left, top, right, bottom = SCENE_BOUNDS
    if not (
        np.all(projected[:, 0] - pixel_radii >= left)
        and np.all(projected[:, 0] + pixel_radii <= right)
        and np.all(projected[:, 1] - pixel_radii >= top)
        and np.all(projected[:, 1] + pixel_radii <= bottom)
    ):
        raise ValueError("projected atom falls outside the safe scene bounds")

    adsorbate = np.flatnonzero(snapshot.tags == 2)
    for left_index, left in enumerate(adsorbate):
        for right in adsorbate[left_index + 1 :]:
            distance = float(np.linalg.norm(snapshot.positions[left] - snapshot.positions[right]))
            cutoff = 1.25 * (covalent_radii[numbers[left]] + covalent_radii[numbers[right]])
            if distance <= cutoff:
                draw.line(
                    (
                        float(projected[left, 0]),
                        float(projected[left, 1]),
                        float(projected[right, 0]),
                        float(projected[right, 1]),
                    ),
                    fill=(67, 77, 89),
                    width=3,
                )

    for index in np.argsort(projected[:, 2]):
        radius = int(pixel_radii[index])
        x, y = float(projected[index, 0]), float(projected[index, 1])
        color = tuple(int(value) for value in colors[index])
        outline = ADSORBATE_OUTLINE if snapshot.tags[index] == 2 else (48, 52, 59)
        width = 3 if snapshot.tags[index] == 2 else 1
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
            outline=outline,
            width=width,
        )
    return np.asarray(image)


def write_video(
    path: str | Path,
    snapshots: Sequence[Snapshot],
    *,
    center: np.ndarray,
    span: float,
) -> None:
    path = Path(path)
    writer = imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_params=["-threads", "1", "-map_metadata", "-1", "-movflags", "+faststart"],
    )
    try:
        for snapshot in snapshots:
            writer.append_data(
                render_frame(
                    snapshot,
                    center=center,
                    span=span,
                )
            )
    finally:
        writer.close()


def probe_video(path: str | Path) -> dict[str, int | float]:
    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        frame_count = reader.count_frames()
        first = reader.get_data(0)
    finally:
        reader.close()
    height, width = first.shape[:2]
    return {
        "width": int(width),
        "height": int(height),
        "fps": float(metadata["fps"]),
        "num_frames": int(frame_count),
    }
