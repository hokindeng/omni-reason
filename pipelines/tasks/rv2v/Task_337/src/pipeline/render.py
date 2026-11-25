"""Deterministic Task 337 status-panel rendering."""

from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from core.base import video_metadata
from .config import status_for_rating


def overlay_bbox(width: int, height: int) -> list[int]:
    panel_width = min(width - 12, max(154, round(width * 0.48)))
    panel_height = min(height - 16, max(78, round(height * 0.44)))
    return [width - panel_width - 8, 8, width - 8, 8 + panel_height]


def _fit_text(
    image: np.ndarray,
    text: str,
    x0: int,
    x1: int,
    baseline: int,
    color: tuple[int, int, int, int],
    start_scale: float,
    thickness: int,
) -> None:
    scale = start_scale
    while scale > 0.30:
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)[0]
        if size[0] <= x1 - x0:
            break
        scale -= 0.02
    cv2.putText(
        image,
        text,
        (x0, baseline),
        cv2.FONT_HERSHEY_DUPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def build_overlay(width: int, height: int, rating: int, destination: Path) -> list[int]:
    status, score = status_for_rating(rating)
    accent = (62, 68, 239, 255) if rating == 0 else (
        (11, 158, 245, 255) if rating == 1 else (94, 197, 34, 255)
    )
    image = np.zeros((height, width, 4), dtype=np.uint8)
    x0, y0, x1, y1 = overlay_bbox(width, height)
    cv2.rectangle(image, (x0, y0), (x1, y1), (32, 18, 11, 235), -1)
    cv2.rectangle(image, (x0, y0), (x0 + 7, y1), accent, -1)
    _fit_text(image, status, x0 + 14, x1 - 6, y0 + 23, (255, 255, 255, 255), 0.52, 1)
    quality = "QUALITY N/A" if score is None else f"QUALITY {score} / 9"
    _fit_text(image, quality, x0 + 14, x1 - 6, y0 + 44, (229, 231, 235, 255), 0.43, 1)
    rail_x0 = x0 + 14
    rail_x1 = x1 - 6
    gap = 3
    tick_width = max(10, (rail_x1 - rail_x0 - 7 * gap) // 8)
    tick_y0 = y0 + 51
    tick_y1 = min(y1 - 5, tick_y0 + 20)
    for index, value in enumerate(range(2, 10)):
        left = rail_x0 + index * (tick_width + gap)
        right = left + tick_width
        fill = accent if score == value else (105, 85, 71, 255)
        cv2.rectangle(image, (left, tick_y0), (right, tick_y1), fill, -1)
        label = str(value)
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.28, 1)[0]
        cv2.putText(
            image,
            label,
            (left + max(1, (tick_width - size[0]) // 2), tick_y1 - 4),
            cv2.FONT_HERSHEY_DUPLEX,
            0.28,
            (255, 255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise RuntimeError(f"cannot write overlay: {destination}")
    return [x0, y0, x1, y1]


def _encode(source: Path, destination: Path, overlay: Path | None = None) -> None:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source)]
    if overlay is not None:
        command.extend(
            ["-i", str(overlay), "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto[v]", "-map", "[v]"]
        )
    else:
        command.extend(["-map", "0:v:0"])
    command.extend(
        [
            "-map_metadata",
            "-1",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    subprocess.run(command, check=True)


def render_pair(source: Path, rating: int, input_video: Path, target_video: Path) -> list[int]:
    source_media = video_metadata(source)
    overlay = target_video.with_suffix(".overlay.png")
    bbox = build_overlay(
        int(source_media["width"]), int(source_media["height"]), rating, overlay
    )
    try:
        _encode(source, input_video)
        _encode(source, target_video, overlay)
    finally:
        overlay.unlink(missing_ok=True)
    if video_metadata(input_video) != video_metadata(target_video):
        raise ValueError("Input/Target media alignment mismatch")
    return bbox


def audit_overlay_pair(input_video: Path, target_video: Path, bbox: list[int]) -> dict:
    input_capture = cv2.VideoCapture(str(input_video))
    target_capture = cv2.VideoCapture(str(target_video))
    if not input_capture.isOpened() or not target_capture.isOpened():
        raise ValueError("cannot decode Input/Target for overlay audit")
    x0, y0, x1, y1 = bbox
    outside_means: list[float] = []
    inside_means: list[float] = []
    frames = 0
    try:
        while True:
            ok_i, frame_i = input_capture.read()
            ok_t, frame_t = target_capture.read()
            if ok_i != ok_t:
                raise ValueError("Input/Target decode length mismatch")
            if not ok_i:
                break
            diff = cv2.absdiff(frame_i, frame_t).astype(np.float32)
            outside = np.ones(diff.shape[:2], dtype=bool)
            outside[max(0, y0 - 8) : min(diff.shape[0], y1 + 9), max(0, x0 - 8) : min(diff.shape[1], x1 + 9)] = False
            outside_means.append(float(diff[outside].mean()))
            inside_means.append(float(diff[y0 : y1 + 1, x0 : x1 + 1].mean()))
            frames += 1
    finally:
        input_capture.release()
        target_capture.release()
    # Both streams are independently H.264 encoded, so allow bounded codec drift
    # outside the expanded panel while still requiring a large panel-local change.
    if frames == 0 or max(outside_means) > 8.0 or min(inside_means) < 8.0:
        raise ValueError("overlay-only decoded-frame audit failed")
    return {
        "decoded_frames": frames,
        "outside_overlay_max_mean_abs": round(max(outside_means), 6),
        "inside_overlay_min_mean_abs": round(min(inside_means), 6),
        "status": "PASS",
    }
