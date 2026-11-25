"""Deterministic, readable top status-bar rendering."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import video_metadata

from .config import (
    BAR_BACKGROUND_RGB,
    BAR_MISTAKE_RGB,
    BAR_NEUTRAL_RGB,
    BAR_OK_RGB,
    BAR_TEXT_RGB,
    ENCODER_PRESET,
    INPUT_CRF,
    OUTPUT_NUM_FRAMES,
    OUTPUT_VIDEO_FPS,
    SOURCE_FRAME_STEP,
    SOURCE_WINDOW_FRAMES,
    TARGET_CRF,
)


def extract_sampled_window(
    source: Path,
    destination: Path,
    *,
    source_start_frame: int,
) -> dict[str, int | float]:
    """Encode one exact 81-frame/10-FPS window from immutable 60-FPS Raw."""

    if source_start_frame < 0:
        raise ValueError("source window cannot begin before frame zero")
    source_end_frame = source_start_frame + SOURCE_WINDOW_FRAMES
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        (
            f"trim=start_frame={source_start_frame}:end_frame={source_end_frame},"
            f"framestep={SOURCE_FRAME_STEP},setpts=N/({OUTPUT_VIDEO_FPS}*TB)"
        ),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        ENCODER_PRESET,
        "-crf",
        str(INPUT_CRF),
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "cfr",
        "-r",
        str(OUTPUT_VIDEO_FPS),
        "-movflags",
        "+faststart",
        "-threads",
        "2",
        str(destination),
    ]
    subprocess.run(command, check=True)
    observed = video_metadata(destination)
    if int(observed["num_frames"]) != OUTPUT_NUM_FRAMES:
        destination.unlink(missing_ok=True)
        raise ValueError("sampled Input frame count drift")
    if abs(float(observed["fps"]) - OUTPUT_VIDEO_FPS) > 0.01:
        destination.unlink(missing_ok=True)
        raise ValueError("sampled Input FPS drift")
    return observed

def bar_geometry(width: int, height: int) -> dict[str, int]:
    # Assembly101 hands and parts occupy the table along the lower edge in both
    # static and egocentric views. Keep a compact panel against the upper edge,
    # where the selected views show the rig/background rather than the action.
    bar_height = min(height, min(132, max(96, round(height * 0.16))))
    status_width = min(round(width * 0.32), max(156, round(width * 0.25)))
    return {
        "x": 0,
        "y": 0,
        "width": width,
        "height": bar_height,
        "status_x": width - status_width,
        "status_width": status_width,
    }


@lru_cache(maxsize=None)
def _font(size: int) -> ImageFont.FreeTypeFont:
    """Return Pillow's pinned bundled Aileron sans-serif font."""

    font = ImageFont.load_default(size=size)
    if font.getname() != ("Aileron", "Regular"):
        raise RuntimeError("Pillow's deterministic bundled Aileron font is unavailable")
    return font


def _text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
) -> tuple[int, int, tuple[int, int, int, int]]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1], box


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    font: ImageFont.FreeTypeFont,
) -> list[str]:
    words = text.split()
    if not words:
        return ["-"]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        proposal = f"{current} {word}"
        if _text_size(draw, proposal, font)[0] <= max_width:
            current = proposal
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def fitted_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    max_width: int,
    max_height: int,
    max_lines: int,
    preferred_size: int,
    minimum_size: int,
) -> tuple[list[str], ImageFont.FreeTypeFont, int]:
    for size in range(preferred_size, minimum_size - 1, -1):
        font = _font(size)
        lines = wrap_text(draw, text, max_width, font)
        spacing = max(2, round(size * 0.18))
        heights = [_text_size(draw, line, font)[1] for line in lines]
        total_height = sum(heights) + spacing * max(0, len(lines) - 1)
        if (
            len(lines) <= max_lines
            and total_height <= max_height
            and all(_text_size(draw, line, font)[0] <= max_width for line in lines)
        ):
            return lines, font, spacing
    raise ValueError(f"status-bar text cannot fit without truncation: {text!r}")


def _draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    *,
    left: int,
    right: int,
    top: int,
    bottom: int,
    font: ImageFont.FreeTypeFont,
    spacing: int,
    color: tuple[int, int, int],
) -> None:
    measurements = [_text_size(draw, line, font) for line in lines]
    total_height = sum(item[1] for item in measurements) + spacing * max(
        0, len(lines) - 1
    )
    y = top + max(0, (bottom - top - total_height) // 2)
    for line, (line_width, line_height, box) in zip(lines, measurements, strict=True):
        x = left + max(0, (right - left - line_width) // 2)
        draw.text((x - box[0], y - box[1]), line, font=font, fill=color)
        y += line_height + spacing


def render_frame(frame: np.ndarray, state: dict[str, Any]) -> tuple[np.ndarray, dict[str, int]]:
    height, width = frame.shape[:2]
    geometry = bar_geometry(width, height)
    bar_height, status_x = geometry["height"], geometry["status_x"]
    rendered = frame.copy()
    panel = Image.new("RGB", (width, bar_height), BAR_BACKGROUND_RGB)
    draw = ImageDraw.Draw(panel)
    # Keep every drawn pixel wholly inside the declared top-bar mask.
    draw.rectangle((0, bar_height - 2, width - 1, bar_height - 1), fill=(220, 224, 230))
    draw.rectangle((status_x, 8, status_x + 1, bar_height - 9), fill=(90, 96, 106))

    labels = list(state["action_labels"])
    action_text = " / ".join(labels) if labels else "-"
    action_left, action_right = 14, status_x - 14
    label_font = _font(max(12, min(17, round(bar_height * 0.13))))
    draw.text(
        (action_left, 8),
        "CURRENT ACTION",
        font=label_font,
        fill=(178, 184, 194),
    )
    action_top = max(28, round(bar_height * 0.27))
    action_lines, action_font, action_spacing = fitted_lines(
        draw,
        action_text,
        max_width=action_right - action_left,
        max_height=bar_height - action_top - 8,
        max_lines=4,
        preferred_size=max(18, min(26, round(bar_height * 0.20))),
        minimum_size=max(13, min(17, round(bar_height * 0.13))),
    )
    _draw_centered_lines(
        draw,
        action_lines,
        left=action_left,
        right=action_right,
        top=action_top,
        bottom=bar_height - 7,
        font=action_font,
        spacing=action_spacing,
        color=BAR_TEXT_RGB,
    )

    status = state["status"]
    if status == "mistake":
        status_color = BAR_MISTAKE_RGB
        status_title = "MISTAKE"
        detail = " / ".join(state["error_types"])
    elif status == "ok":
        status_color = BAR_OK_RGB
        status_title = "OK"
        detail = ""
    elif status == "none":
        status_color = BAR_NEUTRAL_RGB
        status_title = "-"
        detail = ""
    else:
        raise ValueError(f"unknown display status: {status!r}")
    draw.rectangle(
        (status_x + 8, 8, width - 9, bar_height - 8),
        fill=status_color,
    )
    if detail:
        title_font = _font(max(18, min(27, round(bar_height * 0.22))))
        title_width, title_height, title_box = _text_size(draw, status_title, title_font)
        title_x = status_x + (width - status_x - title_width) // 2
        title_top = 15
        draw.text(
            (title_x - title_box[0], title_top - title_box[1]),
            status_title,
            font=title_font,
            fill=BAR_TEXT_RGB,
        )
        detail_top = title_top + title_height + 8
        detail_lines, detail_font, detail_spacing = fitted_lines(
            draw,
            detail,
            max_width=geometry["status_width"] - 28,
            max_height=bar_height - detail_top - 13,
            max_lines=3,
            preferred_size=max(14, min(19, round(bar_height * 0.15))),
            minimum_size=max(12, min(15, round(bar_height * 0.12))),
        )
        _draw_centered_lines(
            draw,
            detail_lines,
            left=status_x + 14,
            right=width - 14,
            top=detail_top,
            bottom=bar_height - 12,
            font=detail_font,
            spacing=detail_spacing,
            color=BAR_TEXT_RGB,
        )
    else:
        title_font = _font(max(22, min(34, round(bar_height * 0.29))))
        _draw_centered_lines(
            draw,
            [status_title],
            left=status_x + 13,
            right=width - 13,
            top=12,
            bottom=bar_height - 12,
            font=title_font,
            spacing=0,
            color=BAR_TEXT_RGB,
        )
    rendered[:bar_height] = np.asarray(panel, dtype=np.uint8)[:, :, ::-1]
    if not np.array_equal(rendered[bar_height:], frame[bar_height:]):
        raise AssertionError("renderer changed pixels outside the bar mask")
    return rendered, geometry


def render_video(
    source: Path,
    destination: Path,
    state_runs: list[dict[str, Any]],
    *,
    expected_num_frames: int,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"unreadable input clip: {source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if declared_frames != expected_num_frames:
        capture.release()
        raise ValueError("input clip frame count differs from frozen manifest")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps:.12g}",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        ENCODER_PRESET,
        "-crf",
        str(TARGET_CRF),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-threads",
        "2",
        str(destination),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    if encoder.stdin is None:
        capture.release()
        raise RuntimeError("failed to open target encoder stdin")
    frame_index = 0
    run_index = 0
    geometry: dict[str, int] | None = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            while frame_index >= int(state_runs[run_index]["end_frame_exclusive"]):
                run_index += 1
                if run_index >= len(state_runs):
                    raise ValueError("display state runs ended before the video")
            run = state_runs[run_index]
            if not int(run["start_frame"]) <= frame_index < int(run["end_frame_exclusive"]):
                raise ValueError("display state-run gap")
            rendered, observed_geometry = render_frame(frame, run)
            geometry = observed_geometry
            encoder.stdin.write(rendered.tobytes())
            frame_index += 1
    finally:
        capture.release()
        encoder.stdin.close()
    return_code = encoder.wait()
    if return_code != 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"target encoder failed with exit code {return_code}")
    if frame_index != expected_num_frames:
        destination.unlink(missing_ok=True)
        raise ValueError(f"decoded frame count mismatch: {frame_index} != {expected_num_frames}")
    observed = video_metadata(destination)
    expected = {"width": width, "height": height, "fps": fps, "num_frames": frame_index}
    for key in ("width", "height", "num_frames"):
        if int(observed[key]) != int(expected[key]):
            raise ValueError(f"target {key} drift")
    if abs(float(observed["fps"]) - fps) > 0.01:
        raise ValueError("target FPS drift")
    return {"media": expected, "bar": geometry}
