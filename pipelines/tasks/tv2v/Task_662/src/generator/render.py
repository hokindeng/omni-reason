"""Deterministic Pillow renderer for Task_662 paired timing videos."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw

from . import config
from .physics import direction_for_scenario, scene_state


Role = Literal["input", "target"]


def _scale(profile_name: str) -> float:
    return int(config.render_profile(profile_name)["width"]) / config.FORMAL_WIDTH


def _scaled_point(
    point: tuple[float, float], supersample: int
) -> tuple[int, int]:
    return (round(point[0] * supersample), round(point[1] * supersample))


def _scaled_box(
    center: tuple[float, float],
    half_width: float,
    half_height: float,
    supersample: int,
) -> tuple[int, int, int, int]:
    return (
        round((center[0] - half_width) * supersample),
        round((center[1] - half_height) * supersample),
        round((center[0] + half_width) * supersample),
        round((center[1] + half_height) * supersample),
    )


def _object_shape(candidate: config.Candidate, *, driver: bool) -> str:
    if candidate.scenario == "block-left-to-right":
        return "block" if driver else "rounded"
    if candidate.scenario == "disc-right-to-left":
        return "disc"
    if candidate.scenario == "ball-top-to-bottom":
        return "disc" if driver else "block"
    return "capsule" if driver else "disc"


def _draw_object(
    draw: ImageDraw.ImageDraw,
    *,
    center: tuple[float, float],
    extent: float,
    shape: str,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    supersample: int,
) -> None:
    direction_padding = extent * (0.28 if shape == "capsule" else 0.0)
    half_width = extent - direction_padding
    half_height = extent + direction_padding
    shadow_center = (center[0] + 3.0, center[1] + 4.0)
    shadow_fill = (22, 27, 33)
    shadow_box = _scaled_box(
        shadow_center, half_width, half_height, supersample
    )
    box = _scaled_box(center, half_width, half_height, supersample)
    width = max(2, round(2 * supersample))
    if shape == "disc":
        draw.ellipse(shadow_box, fill=shadow_fill)
        draw.ellipse(box, fill=fill, outline=outline, width=width)
    elif shape == "rounded" or shape == "capsule":
        radius = round(min(half_width, half_height) * 0.45 * supersample)
        draw.rounded_rectangle(shadow_box, radius=radius, fill=shadow_fill)
        draw.rounded_rectangle(
            box, radius=radius, fill=fill, outline=outline, width=width
        )
    else:
        draw.rectangle(shadow_box, fill=shadow_fill)
        draw.rectangle(box, fill=fill, outline=outline, width=width)

    # A fixed center mark makes object identity and displacement legible without
    # revealing the correct response frame.
    marker = max(2, round(3 * supersample))
    cx, cy = _scaled_point(center, supersample)
    draw.ellipse(
        (cx - marker, cy - marker, cx + marker, cy + marker),
        fill=outline,
    )


def responder_swept_bbox(
    candidate_index: int, profile_name: str
) -> tuple[int, int, int, int]:
    candidate = config.candidate_mapping(candidate_index)
    profile = config.render_profile(profile_name)
    frames = int(profile["frames"])
    initial = scene_state(
        candidate_index,
        role="target",
        frame_index=0,
        profile_name=profile_name,
    ).responder_initial_center
    final = scene_state(
        candidate_index,
        role="target",
        frame_index=frames - 1,
        profile_name=profile_name,
    ).responder_center
    extent = (candidate.object_scale + 2) * _scale(profile_name)
    # Include the four-pixel shadow offset plus the Lanczos antialias support.
    # A twelve-pixel formal margin is still much smaller than the next static
    # scene feature and keeps the preservation check responder-local.
    padding = 12 * _scale(profile_name)
    x0 = max(0, int(min(initial[0], final[0]) - extent - padding))
    y0 = max(0, int(min(initial[1], final[1]) - extent - padding))
    x1 = min(int(profile["width"]), int(max(initial[0], final[0]) + extent + padding + 1))
    y1 = min(int(profile["height"]), int(max(initial[1], final[1]) + extent + padding + 1))
    return (x0, y0, x1, y1)


def render_frame_image(
    candidate_index: int,
    role: Role,
    frame_index: int,
    profile_name: str,
) -> Image.Image:
    candidate = config.candidate_mapping(candidate_index)
    profile = config.render_profile(profile_name)
    frames = int(profile["frames"])
    if role not in ("input", "target"):
        raise ValueError(f"unsupported role: {role}")
    if not 0 <= frame_index < frames:
        raise ValueError(f"frame index must be in [0, {frames - 1}]")
    width = int(profile["width"])
    height = int(profile["height"])
    supersample = int(profile["supersample"])
    palette = candidate.palette
    image = Image.new(
        "RGB",
        (width * supersample, height * supersample),
        palette.background_rgb,
    )
    draw = ImageDraw.Draw(image)

    grid_step = round(24 * _scale(profile_name) * supersample)
    grid_step = max(grid_step, 12)
    grid_offset = (candidate.variant * 5) % grid_step
    for x in range(grid_offset, width * supersample, grid_step):
        draw.line((x, 0, x, height * supersample), fill=palette.grid_rgb, width=1)
    for y in range(grid_offset, height * supersample, grid_step):
        draw.line((0, y, width * supersample, y), fill=palette.grid_rgb, width=1)

    direction = direction_for_scenario(candidate.scenario)
    center = (width / 2.0, height / 2.0)
    rail_half = round(4 * supersample)
    margin = round(16 * supersample)
    if direction[0] != 0.0:
        cy = round(center[1] * supersample)
        draw.rounded_rectangle(
            (margin, cy - rail_half, width * supersample - margin, cy + rail_half),
            radius=rail_half,
            fill=palette.rail_rgb,
        )
    else:
        cx = round(center[0] * supersample)
        draw.rounded_rectangle(
            (cx - rail_half, margin, cx + rail_half, height * supersample - margin),
            radius=rail_half,
            fill=palette.rail_rgb,
        )

    # Deterministic static bolts add scene variation while remaining identical
    # in Input and Target.
    bolt_radius = max(2, round(3 * supersample))
    for offset in (0.18, 0.82):
        bx = round(width * offset * supersample)
        by = round(height * (0.19 + 0.03 * (candidate.variant % 3)) * supersample)
        draw.ellipse(
            (bx - bolt_radius, by - bolt_radius, bx + bolt_radius, by + bolt_radius),
            fill=palette.rail_rgb,
            outline=palette.outline_rgb,
        )

    state = scene_state(
        candidate_index,
        role=role,
        frame_index=frame_index,
        profile_name=profile_name,
    )
    driver_extent = candidate.object_scale * _scale(profile_name)
    responder_extent = (candidate.object_scale + 2) * _scale(profile_name)
    _draw_object(
        draw,
        center=state.responder_center,
        extent=responder_extent,
        shape=_object_shape(candidate, driver=False),
        fill=palette.responder_rgb,
        outline=palette.outline_rgb,
        supersample=supersample,
    )
    _draw_object(
        draw,
        center=state.driver_center,
        extent=driver_extent,
        shape=_object_shape(candidate, driver=True),
        fill=palette.driver_rgb,
        outline=palette.outline_rgb,
        supersample=supersample,
    )

    if supersample != 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def render_frame_bytes(
    candidate_index: int,
    role: Role,
    frame_index: int,
    profile_name: str,
) -> bytes:
    return render_frame_image(
        candidate_index, role, frame_index, profile_name
    ).tobytes()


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
        "-g",
        "1",
        "-keyint_min",
        "1",
        "-bf",
        "0",
        "-sc_threshold",
        "0",
        "-flags:v",
        "+bitexact",
        "-fflags",
        "+bitexact",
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
        destination.unlink(missing_ok=True)
        raise
    finally:
        process.stdin.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    process.stderr.close()
    return_code = process.wait()
    if return_code != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg render failed ({return_code}): {stderr[-4000:]}")
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise RuntimeError("FFmpeg did not create a non-empty video")
