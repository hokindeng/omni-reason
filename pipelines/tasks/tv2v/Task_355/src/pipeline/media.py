"""Deterministic word-card rendering, lossless caption overlay, and decode audit."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    CARD_BACKGROUND_RGBA,
    CARD_HEIGHT_FRACTION,
    CARD_HORIZONTAL_PADDING_FRACTION,
    CARD_MIN_HEIGHT,
    CARD_STROKE_RGBA,
    CARD_STROKE_WIDTH,
    CARD_TEXT_RGBA,
)


def _run(command: list[str]) -> None:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"media command failed ({result.returncode}): {detail}")


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode video: {path}")
    result = {
        "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
    }
    capture.release()
    if any(value <= 0 for value in result.values()):
        raise ValueError(f"invalid video metadata: {result}")
    return result


def render_word_card(label: str, width: int, video_height: int, output: Path) -> int:
    if not label or label != " ".join(label.split()) or any(ord(char) < 32 for char in label):
        raise ValueError("caption label is not normalized printable text")
    height = max(CARD_MIN_HEIGHT, int(round(video_height * CARD_HEIGHT_FRACTION)))
    if height >= video_height or width < 160:
        raise ValueError("video geometry is too small for the frozen caption card")
    image = Image.new("RGBA", (width, height), CARD_BACKGROUND_RGBA)
    draw = ImageDraw.Draw(image)
    horizontal_padding = max(12, int(round(width * CARD_HORIZONTAL_PADDING_FRACTION)))
    max_text_width = width - horizontal_padding * 2
    max_text_height = int(round(height * 0.62))
    selected = None
    for size in range(max_text_height, 11, -1):
        font = ImageFont.load_default(size=size)
        box = draw.textbbox((0, 0), label, font=font, stroke_width=CARD_STROKE_WIDTH)
        if box[2] - box[0] <= max_text_width and box[3] - box[1] <= max_text_height:
            selected = (font, box)
            break
    if selected is None:
        raise ValueError(f"caption does not fit frozen safe area: {label}")
    font, box = selected
    x = (width - (box[2] - box[0])) // 2 - box[0]
    y = (height - (box[3] - box[1])) // 2 - box[1]
    draw.text(
        (x, y),
        label,
        font=font,
        fill=CARD_TEXT_RGBA,
        stroke_width=CARD_STROKE_WIDTH,
        stroke_fill=CARD_STROKE_RGBA,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", compress_level=9, optimize=False)
    return height


def overlay_card(input_video: Path, card: Path, output: Path, num_frames: int) -> None:
    _run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(input_video),
            "-loop",
            "1",
            "-i",
            str(card),
            "-filter_complex",
            "[0:v][1:v]overlay=0:H-h:shortest=1[v]",
            "-map",
            "[v]",
            "-an",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-frames:v",
            str(num_frames),
            str(output),
        ]
    )


def audit_pair(input_video: Path, target_video: Path, card_height: int) -> dict[str, int]:
    source = cv2.VideoCapture(str(input_video))
    target = cv2.VideoCapture(str(target_video))
    if not source.isOpened() or not target.isOpened():
        raise ValueError("cannot decode Input/Target pair")
    frames = 0
    outside_max = 0
    changed_inside = 0
    while True:
        source_ok, source_frame = source.read()
        target_ok, target_frame = target.read()
        if source_ok != target_ok:
            raise ValueError("Input/Target frame-count mismatch")
        if not source_ok:
            break
        if source_frame.shape != target_frame.shape:
            raise ValueError("Input/Target geometry mismatch")
        boundary = source_frame.shape[0] - card_height
        delta = np.abs(source_frame.astype(np.int16) - target_frame.astype(np.int16))
        safe_boundary = max(0, boundary - 8)
        if safe_boundary:
            outside_max = max(outside_max, int(delta[:safe_boundary].max()))
        changed_inside += int(np.count_nonzero(np.any(delta[boundary:] != 0, axis=2)))
        frames += 1
    source.release()
    target.release()
    if frames <= 0 or outside_max > 3 or changed_inside <= 0:
        raise ValueError(
            f"overlay audit failed: frames={frames}, outside_max={outside_max}, "
            f"changed_inside={changed_inside}"
        )
    return {
        "decoded_frame_count": frames,
        "outside_overlay_max_channel_delta": outside_max,
        "changed_overlay_pixels": changed_inside,
    }
