"""Deterministic Pillow renderer for Task_617 analog-clock videos."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw

from . import config


Role = Literal["input", "target"]


def _point(
    center: tuple[float, float], radius: float, angle: float
) -> tuple[int, int]:
    return (
        round(center[0] + radius * math.cos(angle)),
        round(center[1] + radius * math.sin(angle)),
    )


def _hand(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    *,
    angle: float,
    forward: float,
    backward: float,
    fill: tuple[int, int, int],
    width: int,
) -> None:
    start = _point(center, -backward, angle)
    end = _point(center, forward, angle)
    draw.line((start, end), fill=fill, width=width)
    radius = max(1, width // 2)
    draw.ellipse(
        (end[0] - radius, end[1] - radius, end[0] + radius, end[1] + radius),
        fill=fill,
    )


def render_frame_image(
    candidate_index: int,
    role: Role,
    frame_index: int,
    profile_name: str,
) -> Image.Image:
    if role not in ("input", "target"):
        raise ValueError(f"unsupported role: {role}")
    candidate = config.candidate_mapping(candidate_index)
    profile = config.render_profile(profile_name)
    frames = int(profile["frames"])
    if not 0 <= frame_index < frames:
        raise ValueError(f"frame index must be in [0, {frames - 1}]")
    width = int(profile["width"])
    height = int(profile["height"])
    scale = int(profile["supersample"])
    canvas_width, canvas_height = width * scale, height * scale
    style = candidate.style
    image = Image.new("RGB", (canvas_width, canvas_height), style.background_rgb)
    draw = ImageDraw.Draw(image)
    center = (canvas_width / 2.0, canvas_height / 2.0)
    radius = min(canvas_width, canvas_height) * 0.405

    shadow_rgb = tuple(max(0, value - 32) for value in style.background_rgb)
    shadow = round(4 * scale)
    draw.ellipse(
        (
            center[0] - radius + shadow,
            center[1] - radius + shadow,
            center[0] + radius + shadow,
            center[1] + radius + shadow,
        ),
        fill=shadow_rgb,
    )
    rim_width = round(6 * scale)
    draw.ellipse(
        (
            center[0] - radius,
            center[1] - radius,
            center[0] + radius,
            center[1] + radius,
        ),
        fill=style.face_rgb,
        outline=style.rim_rgb,
        width=rim_width,
    )

    for tick in range(60):
        angle = tick / 60.0 * math.tau - math.pi / 2.0
        is_hour = tick % 5 == 0
        outer = radius * 0.89
        inner = radius * (0.77 if is_hour else 0.83)
        tick_width = round((4 if is_hour else 2) * scale)
        draw.line(
            (_point(center, inner, angle), _point(center, outer, angle)),
            fill=style.tick_rgb,
            width=tick_width,
        )

    elapsed = frame_index / float(profile["fps"])
    seconds = candidate.start_time_seconds + elapsed
    if role == "target":
        seconds += candidate.shift_minutes * 60
    hour_angle = (
        seconds % config.SECONDS_PER_CYCLE
    ) / config.SECONDS_PER_CYCLE * math.tau - math.pi / 2.0
    minute_angle = (seconds % 3600.0) / 3600.0 * math.tau - math.pi / 2.0
    second_angle = (seconds % 60.0) / 60.0 * math.tau - math.pi / 2.0

    _hand(
        draw,
        center,
        angle=hour_angle,
        forward=radius * 0.48,
        backward=radius * 0.08,
        fill=style.hour_hand_rgb,
        width=round(8 * scale),
    )
    _hand(
        draw,
        center,
        angle=minute_angle,
        forward=radius * 0.69,
        backward=radius * 0.10,
        fill=style.minute_hand_rgb,
        width=round(5 * scale),
    )
    _hand(
        draw,
        center,
        angle=second_angle,
        forward=radius * 0.76,
        backward=radius * 0.14,
        fill=style.second_hand_rgb,
        width=round(2 * scale),
    )
    hub = round(7 * scale)
    draw.ellipse(
        (
            center[0] - hub,
            center[1] - hub,
            center[0] + hub,
            center[1] + hub,
        ),
        fill=style.second_hand_rgb,
        outline=style.rim_rgb,
        width=max(1, round(1 * scale)),
    )

    if scale != 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def render_frame_bytes(
    candidate_index: int,
    role: Role,
    frame_index: int,
    profile_name: str,
) -> bytes:
    return render_frame_image(candidate_index, role, frame_index, profile_name).tobytes()


def render_video(
    output_path: str | Path,
    *,
    candidate_index: int,
    role: Role,
    profile_name: str,
    ffmpeg: str,
) -> None:
    destination = Path(output_path)
    if destination.exists():
        raise ValueError(f"refusing to overwrite existing video: {destination}")
    profile = config.render_profile(profile_name)
    width = int(profile["width"])
    height = int(profile["height"])
    fps = int(profile["fps"])
    frames = int(profile["frames"])
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-frames:v",
        str(frames),
        "-an",
        "-map_metadata",
        "-1",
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
        "-x264-params",
        "threads=1:lookahead_threads=1:sliced_threads=0:force-cfr=1",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stderr is not None
    try:
        for frame_index in range(frames):
            process.stdin.write(
                render_frame_bytes(
                    candidate_index,
                    role,
                    frame_index,
                    profile_name,
                )
            )
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    process.stderr.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"FFmpeg render failed ({return_code}): {stderr[-4000:]}")
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("FFmpeg did not create a non-empty video")
