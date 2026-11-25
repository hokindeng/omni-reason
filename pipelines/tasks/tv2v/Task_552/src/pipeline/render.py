"""Deterministic visual contract for Task_552."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import CONTENT_HEIGHT, FPS, HEIGHT, NUM_FRAMES, PANEL_HEIGHT, WIDTH
from .selection import Place


def option_box(index: int) -> tuple[int, int, int, int]:
    if index not in range(4):
        raise ValueError("option index must be 0..3")
    cell = WIDTH // 4
    return index * cell + 9, CONTENT_HEIGHT + 12, (index + 1) * cell - 10, HEIGHT - 12


def answer_box(index: int) -> tuple[int, int, int, int]:
    if index not in range(4):
        raise ValueError("option index must be 0..3")
    cell = WIDTH // 4
    return index * cell + 6, CONTENT_HEIGHT + 9, (index + 1) * cell - 7, HEIGHT - 9


def _rounded_rectangle(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    radius: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    x1, y1, x2, y2 = box
    if thickness < 0:
        cv2.rectangle(frame, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(frame, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for center in (
            (x1 + radius, y1 + radius),
            (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius),
            (x2 - radius, y2 - radius),
        ):
            cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)
        return
    cv2.line(frame, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + radius, y1 + radius), (radius, radius), 0, 180, 270, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - radius, y1 + radius), (radius, radius), 0, 270, 360, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x1 + radius, y2 - radius), (radius, radius), 0, 90, 180, color, thickness, cv2.LINE_AA)
    cv2.ellipse(frame, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _fit_ascii(
    text: str, max_width: int, initial_scale: float, thickness: int
) -> float:
    if not text.isascii() or any(ord(char) < 32 for char in text):
        raise ValueError("formal option labels must use printable English ASCII")
    scale = initial_scale
    while scale >= 0.38:
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
        if width <= max_width:
            return scale
        scale -= 0.05
    raise ValueError(f"option label is too long to render: {text}")


def _centered_text(
    frame: np.ndarray,
    text: str,
    center_x: int,
    baseline_y: int,
    scale: float,
    thickness: int,
    color: tuple[int, int, int],
) -> None:
    scale = _fit_ascii(text, WIDTH // 4 - 30, scale, thickness)
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    cv2.putText(
        frame,
        text,
        (center_x - size[0] // 2, baseline_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def letterbox(frame: np.ndarray) -> np.ndarray:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("source frame must be BGR uint8 video")
    height, width = frame.shape[:2]
    scale = min(WIDTH / width, CONTENT_HEIGHT / height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(
        frame, (resized_width, resized_height), interpolation=interpolation
    )
    result = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    x = (WIDTH - resized_width) // 2
    y = (CONTENT_HEIGHT - resized_height) // 2
    result[y : y + resized_height, x : x + resized_width] = resized
    return result


def options_panel(options: list[Place]) -> np.ndarray:
    if len(options) != 4:
        raise ValueError("exactly four options are required")
    panel = np.full((PANEL_HEIGHT, WIDTH, 3), (49, 34, 20), dtype=np.uint8)
    cell = WIDTH // 4
    for index, place in enumerate(options):
        x1, y1, x2, y2 = option_box(index)
        local_box = (x1, y1 - CONTENT_HEIGHT, x2, y2 - CONTENT_HEIGHT)
        _rounded_rectangle(panel, local_box, radius=10, color=(74, 54, 34), thickness=-1)
        _rounded_rectangle(panel, local_box, radius=10, color=(139, 116, 100), thickness=2)
        center = index * cell + cell // 2
        _centered_text(panel, place.city, center, 46, 0.94, 1, (255, 255, 255))
        _centered_text(panel, place.country, center, 78, 0.62, 1, (230, 213, 197))
    return panel


def input_frame(source: np.ndarray, options: list[Place]) -> np.ndarray:
    result = letterbox(source)
    result[CONTENT_HEIGHT:] = options_panel(options)
    return result


def target_frame(rendered_input: np.ndarray, correct_index: int) -> np.ndarray:
    if rendered_input.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("rendered input must match the canonical frame size")
    result = rendered_input.copy()
    _rounded_rectangle(
        result,
        answer_box(correct_index),
        radius=12,
        color=(154, 243, 53),
        thickness=7,
    )
    return result


def _writer(path: Path):
    stream = imageio_ffmpeg.write_frames(
        str(path),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=[
            "-crf",
            "16",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            "-x264-params",
            "keyint=10:min-keyint=10:scenecut=0:threads=1",
        ],
    )
    stream.send(None)
    return stream


def render_videos(
    frames: list[np.ndarray], options: list[Place], correct_index: int, output: Path
) -> None:
    if len(frames) != NUM_FRAMES:
        raise ValueError("exactly 80 real source frames are required")
    output.mkdir(parents=True, exist_ok=False)
    input_writer = _writer(output / "input_video.mp4")
    target_writer = _writer(output / "target_video.mp4")
    try:
        for frame in frames:
            rendered = input_frame(frame, options)
            target = target_frame(rendered, correct_index)
            input_writer.send(cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB).tobytes())
            target_writer.send(cv2.cvtColor(target, cv2.COLOR_BGR2RGB).tobytes())
    finally:
        input_writer.close()
        target_writer.close()
