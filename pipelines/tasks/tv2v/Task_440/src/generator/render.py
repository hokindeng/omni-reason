"""Deterministic Pillow rendering and FFmpeg encoding for Task_440."""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from . import config
from .simulation import FrameTruth, Grid

BACKGROUND = ((21, 27, 38), (25, 31, 42), (20, 30, 34), (31, 27, 38))
MATERIAL_COLOR = {
    "cloth": (98, 154, 210),
    "sponge": (222, 178, 76),
    "rubber": (86, 169, 128),
    "thin_plate": (147, 152, 170),
}


def force_directions(candidate: config.Candidate) -> tuple[tuple[int, int], ...]:
    """Return screen-space force directions in actuator order.

    Horizontal pairs are ordered left/right for axial loads and top/bottom for
    shear. Screen-space positive y points downward.
    """
    if candidate.load_type == "tension":
        return ((-1, 0), (1, 0))
    if candidate.load_type == "compression":
        return ((1, 0), (-1, 0))
    if candidate.load_type == "shear":
        return ((-1, 0), (1, 0))
    return ((0, 1),)


def ffmpeg_executable() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def verify_locked_runtime() -> dict[str, str]:
    import imageio_ffmpeg
    import PIL

    binary = Path(ffmpeg_executable())
    facts = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "pillow": PIL.__version__,
        "imageio_ffmpeg": imageio_ffmpeg.__version__,
        "ffmpeg_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    expected = {
        "python": "3.12.11",
        "machine": "x86_64",
        "pillow": "11.3.0",
        "imageio_ffmpeg": "0.6.0",
        "ffmpeg_sha256": "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99",
    }
    if facts != expected:
        raise ValueError(f"formal runtime mismatch: observed={facts}")
    return facts


def _pixel(point: tuple[float, float]) -> tuple[int, int]:
    return (
        round(config.WIDTH / 2 + point[0] * 112),
        round(config.HEIGHT / 2 + point[1] * 103),
    )


def _boundary(grid: Grid) -> list[tuple[int, int]]:
    top = [_pixel(point) for point in grid[0]]
    right = [_pixel(row[-1]) for row in grid[1:]]
    bottom = [_pixel(point) for point in reversed(grid[-1][:-1])]
    left = [_pixel(row[0]) for row in reversed(grid[1:-1])]
    return top + right + bottom + left


def _heat(value: float, scale: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, value / max(scale, 1e-9)))
    if t < 0.33:
        local = t / 0.33
        return (
            round(36 + 20 * local),
            round(91 + 153 * local),
            round(214 - 64 * local),
        )
    if t < 0.67:
        local = (t - 0.33) / 0.34
        return (
            round(56 + 199 * local),
            round(244 - 28 * local),
            round(150 - 110 * local),
        )
    local = (t - 0.67) / 0.33
    return (255, round(216 - 166 * local), round(40 - 12 * local))


def _blend(
    left: tuple[int, int, int], right: tuple[int, int, int], alpha: float
) -> tuple[int, int, int]:
    return tuple(
        round((1.0 - alpha) * left[index] + alpha * right[index]) for index in range(3)
    )


def _draw_arrow(
    draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]
) -> None:
    draw.line((start, end), fill=(255, 69, 58), width=5)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    for delta in (-0.55, 0.55):
        tip = (
            round(end[0] - 14 * math.cos(angle + delta)),
            round(end[1] - 14 * math.sin(angle + delta)),
        )
        draw.line((end, tip), fill=(255, 69, 58), width=5)


def _draw_actuator(
    draw: ImageDraw.ImageDraw, truth: FrameTruth, candidate: config.Candidate
) -> None:
    boundary = _boundary(truth.grid)
    xs = [point[0] for point in boundary]
    ys = [point[1] for point in boundary]
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    metal = (186, 193, 204)
    dark = (77, 84, 96)
    if candidate.load_type in {"tension", "compression"}:
        draw.rectangle(
            (left - 17, top + 18, left + 2, bottom - 18),
            fill=metal,
            outline=dark,
            width=2,
        )
        draw.rectangle(
            (right - 2, top + 18, right + 17, bottom - 18),
            fill=metal,
            outline=dark,
            width=2,
        )
    elif candidate.load_type == "shear":
        draw.rectangle(
            (left + 20, top - 14, right - 20, top + 3),
            fill=metal,
            outline=dark,
            width=2,
        )
        draw.rectangle(
            (left + 20, bottom - 3, right - 20, bottom + 14),
            fill=metal,
            outline=dark,
            width=2,
        )
    else:
        center_x = _pixel((candidate.indenter_x, 0.0))[0]
        tip_y = top + round(34 * truth.load_fraction)
        draw.rectangle(
            (center_x - 9, 22, center_x + 9, tip_y - 8),
            fill=metal,
            outline=dark,
            width=2,
        )
        draw.ellipse(
            (center_x - 14, tip_y - 14, center_x + 14, tip_y + 14),
            fill=metal,
            outline=dark,
            width=2,
        )


def _draw_force_overlay(
    draw: ImageDraw.ImageDraw, truth: FrameTruth, candidate: config.Candidate
) -> None:
    boundary = _boundary(truth.grid)
    xs = [point[0] for point in boundary]
    ys = [point[1] for point in boundary]
    left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    directions = force_directions(candidate)
    if candidate.load_type == "tension":
        _draw_arrow(
            draw, (left + 4, (top + bottom) // 2), (left - 38, (top + bottom) // 2)
        )
        _draw_arrow(
            draw, (right - 4, (top + bottom) // 2), (right + 38, (top + bottom) // 2)
        )
    elif candidate.load_type == "compression":
        _draw_arrow(
            draw, (left - 38, (top + bottom) // 2), (left + 6, (top + bottom) // 2)
        )
        _draw_arrow(
            draw, (right + 38, (top + bottom) // 2), (right - 6, (top + bottom) // 2)
        )
    elif candidate.load_type == "shear":
        center_x = (left + right) // 2
        top_dx, bottom_dx = directions[0][0], directions[1][0]
        _draw_arrow(
            draw,
            (center_x - 38 * top_dx, top - 22),
            (center_x + 22 * top_dx, top - 22),
        )
        _draw_arrow(
            draw,
            (center_x - 38 * bottom_dx, bottom + 22),
            (center_x + 22 * bottom_dx, bottom + 22),
        )
    else:
        center_x = _pixel((candidate.indenter_x, 0.0))[0]
        _draw_arrow(draw, (center_x, top - 52), (center_x, top - 10))


def render_frame(
    truth: FrameTruth, candidate: config.Candidate, *, target: bool
) -> Image.Image:
    image = Image.new(
        "RGB", (config.WIDTH, config.HEIGHT), BACKGROUND[candidate.background_variant]
    )
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (10, 10, config.WIDTH - 11, config.HEIGHT - 11),
        radius=12,
        outline=(62, 74, 91),
        width=2,
    )
    base = MATERIAL_COLOR[candidate.material]
    scale = max(0.04, candidate.intensity_value * candidate.stiffness_scale * 1.25)
    for row in range(config.GRID_ROWS - 1):
        for column in range(config.GRID_COLUMNS - 1):
            polygon = [
                _pixel(truth.grid[row][column]),
                _pixel(truth.grid[row][column + 1]),
                _pixel(truth.grid[row + 1][column + 1]),
                _pixel(truth.grid[row + 1][column]),
            ]
            fill = base
            if target:
                fill = _blend(base, _heat(truth.cell_strain[row][column], scale), 0.72)
            draw.polygon(polygon, fill=fill)
    for row in truth.grid:
        draw.line([_pixel(point) for point in row], fill=(42, 55, 72), width=1)
    for column in range(config.GRID_COLUMNS):
        draw.line(
            [_pixel(row[column]) for row in truth.grid], fill=(42, 55, 72), width=1
        )
    _draw_actuator(draw, truth, candidate)
    if target:
        draw.line(
            _boundary(truth.grid) + [_boundary(truth.grid)[0]],
            fill=(255, 80, 76),
            width=3,
            joint="curve",
        )
        _draw_force_overlay(draw, truth, candidate)
        draw.rectangle((18, 278, 142, 299), fill=(12, 16, 24), outline=(110, 120, 136))
        for offset in range(100):
            draw.line(
                (27 + offset, 284, 27 + offset, 292),
                fill=_heat(offset / 99 * scale, scale),
            )
        draw.text((18, 18), "STRAIN", fill=(245, 247, 250))
    else:
        draw.text((18, 18), candidate.material.upper(), fill=(222, 226, 234))
    return image


def render_pair(
    frames: tuple[FrameTruth, ...], candidate: config.Candidate
) -> tuple[tuple[Image.Image, ...], tuple[Image.Image, ...]]:
    inputs = tuple(render_frame(frame, candidate, target=False) for frame in frames)
    targets = tuple(render_frame(frame, candidate, target=True) for frame in frames)
    return inputs, targets


def frames_sha256(frames: Iterable[Image.Image]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.tobytes())
    return digest.hexdigest()


def encode_frames(frames: tuple[Image.Image, ...], output: Path) -> None:
    command = [
        ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{config.WIDTH}x{config.HEIGHT}",
        "-r",
        str(config.FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"FFmpeg encoding failed with exit code {return_code}")


def verify_decoded(
    path: Path, expected_frames: tuple[Image.Image, ...]
) -> dict[str, object]:
    command = [
        ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    decoded = subprocess.run(command, check=True, capture_output=True).stdout
    frame_bytes = config.WIDTH * config.HEIGHT * 3
    if len(decoded) != frame_bytes * config.NUM_FRAMES:
        raise ValueError("decoded frame count/shape mismatch")
    expected = b"".join(frame.tobytes() for frame in expected_frames)
    mean_abs = sum(
        abs(left - right) for left, right in zip(decoded, expected, strict=True)
    ) / len(expected)
    if mean_abs > 7.0:
        raise ValueError(f"decoded media drift exceeds tolerance: {mean_abs:.4f}")
    return {
        "decoded_frames": config.NUM_FRAMES,
        "mean_absolute_rgb_error": round(mean_abs, 6),
    }
