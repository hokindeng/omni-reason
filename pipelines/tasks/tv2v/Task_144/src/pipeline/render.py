"""Deterministic VIPSeg mask rendering and H.264 encoding."""

from __future__ import annotations

import colorsys
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from .config import BASE_PALETTE, FPS


def numeric_stem(path: Path) -> int:
    return int(path.stem)


def fixed_palette(size: int) -> list[tuple[int, int, int]]:
    """Keep approved colors first, then add deterministic distinct non-black colors."""
    colors = list(BASE_PALETTE)
    used = set(colors)
    index = 0
    while len(colors) < size:
        hue = (index * 0.618033988749895) % 1.0
        saturation = (0.62, 0.78, 0.92)[(index // 17) % 3]
        value = (0.78, 0.90, 1.0)[(index // 51) % 3]
        candidate = tuple(
            round(channel * 255)
            for channel in colorsys.hsv_to_rgb(hue, saturation, value)
        )
        index += 1
        if candidate != (0, 0, 0) and candidate not in used:
            colors.append(candidate)
            used.add(candidate)
    return colors[:size]


def render_masks(
    mask_paths: list[Path], output_dir: Path
) -> dict[int, tuple[int, int, int]]:
    identities = sorted(
        {
            int(value)
            for path in mask_paths
            for value in np.unique(np.asarray(Image.open(path)))
            if int(value) >= 125
        }
    )
    palette = fixed_palette(len(identities))
    if len(identities) != len(palette):
        raise RuntimeError("palette length mismatch")
    colors = dict(zip(identities, palette))
    output_dir.mkdir(parents=True)
    for frame_index, path in enumerate(mask_paths):
        mask = np.asarray(Image.open(path))
        rendered = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for identity, rgb in colors.items():
            rendered[mask == identity] = rgb[::-1]
        if not cv2.imwrite(str(output_dir / f"{frame_index:06d}.png"), rendered):
            raise RuntimeError(f"failed to write rendered frame: {path}")
    return colors


def encode(frames: list[Path], destination: Path) -> dict[str, int | float]:
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise ValueError(f"unreadable frame: {frames[0]}")
    height, width = first.shape[:2]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(FPS),
        "-i",
        str(frames[0].parent / f"%06d{frames[0].suffix}"),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    subprocess.run(command, check=True)
    return {"width": width, "height": height, "fps": FPS, "num_frames": len(frames)}
