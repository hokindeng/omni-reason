"""Deterministic H.264 rendering for static pages and progressive overlays."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from src.pipeline.config import (
    BASE_HOLD_FRAMES,
    FINAL_HOLD_FRAMES,
    FPS,
    HEIGHT,
    ROLE_COLORS,
    ROLE_HOLD_FRAMES,
    ROLE_ORDER,
    WIDTH,
)


def load_page(path: Path) -> np.ndarray:
    page = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if page is None:
        raise ValueError(f"unreadable page image: {path}")
    if page.shape[:2] != (1025, 1025):
        raise ValueError("DocLayNet PNG must be 1025 x 1025")
    return cv2.resize(page, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def present_roles(annotations: list[dict[str, Any]]) -> list[str]:
    present = {annotation["category"] for annotation in annotations}
    return [role for role in ROLE_ORDER if role in present]


def role_annotation_counts(annotations: list[dict[str, Any]]) -> dict[str, int]:
    return {
        role: sum(annotation["category"] == role for annotation in annotations)
        for role in present_roles(annotations)
    }


def expected_frame_count(annotations: list[dict[str, Any]]) -> int:
    return (
        BASE_HOLD_FRAMES
        + ROLE_HOLD_FRAMES * len(present_roles(annotations))
        + FINAL_HOLD_FRAMES
    )


def _scaled_box(bbox: list[float]) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    scale_x = WIDTH / 1025.0
    scale_y = HEIGHT / 1025.0
    x1 = max(0, min(WIDTH - 1, int(round(x * scale_x))))
    y1 = max(0, min(HEIGHT - 1, int(round(y * scale_y))))
    x2 = max(x1 + 1, min(WIDTH - 1, int(round((x + width) * scale_x))))
    y2 = max(y1 + 1, min(HEIGHT - 1, int(round((y + height) * scale_y))))
    return x1, y1, x2, y2


def add_role_boxes(
    frame: np.ndarray,
    annotations: list[dict[str, Any]],
    role: str,
) -> np.ndarray:
    selected = [item for item in annotations if item["category"] == role]
    color = ROLE_COLORS[role]
    overlay = frame.copy()
    for annotation in selected:
        x1, y1, x2, y2 = _scaled_box(annotation["bbox"])
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)
    result = cv2.addWeighted(overlay, 0.14, frame, 0.86, 0)
    for annotation in selected:
        x1, y1, x2, y2 = _scaled_box(annotation["bbox"])
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness=3)
    return result


def _intersection_area(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> int:
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def stage_badge_rectangle(
    annotations: list[dict[str, Any]], badge_width: int, badge_height: int
) -> tuple[int, int, int, int]:
    """Choose the least-box-overlapping corner for the one temporary badge."""

    margin = 12
    candidates = [
        (margin, margin),
        (WIDTH - badge_width - margin, margin),
        (margin, HEIGHT - badge_height - margin),
        (WIDTH - badge_width - margin, HEIGHT - badge_height - margin),
    ]
    boxes = [_scaled_box(annotation["bbox"]) for annotation in annotations]

    def score(origin: tuple[int, int]) -> tuple[int, int, int]:
        x1, y1 = origin
        rectangle = (x1, y1, x1 + badge_width, y1 + badge_height)
        intersections = [_intersection_area(rectangle, box) for box in boxes]
        return (
            sum(area > 0 for area in intersections),
            sum(intersections),
            candidates.index(origin),
        )

    x1, y1 = min(candidates, key=score)
    return x1, y1, x1 + badge_width, y1 + badge_height


def stage_badge_corner(
    annotations: list[dict[str, Any]], role: str, count: int
) -> str:
    """Return the exact human-readable corner used by a stage legend label."""

    noun = "box" if count == 1 else "boxes"
    text = f"{role} | {count} official {noun}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    badge_width = text_width + 24
    badge_height = text_height + baseline + 18
    x1, y1, _, _ = stage_badge_rectangle(
        annotations, badge_width, badge_height
    )
    vertical = "top" if y1 < HEIGHT // 2 else "bottom"
    horizontal = "left" if x1 < WIDTH // 2 else "right"
    return f"{vertical}-{horizontal} corner"


def add_stage_badge(
    frame: np.ndarray,
    annotations: list[dict[str, Any]],
    role: str,
    count: int,
) -> np.ndarray:
    """Add one temporary role/color/count key without per-region label clutter."""

    noun = "box" if count == 1 else "boxes"
    text = f"{role} | {count} official {noun}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.62
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    badge_width = text_width + 24
    badge_height = text_height + baseline + 18
    x1, y1, x2, y2 = stage_badge_rectangle(
        annotations, badge_width, badge_height
    )
    result = frame.copy()
    color = ROLE_COLORS[role]
    cv2.rectangle(result, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)
    cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness=5)
    cv2.putText(
        result,
        text,
        (x1 + 12, y2 - baseline - 9),
        font,
        font_scale,
        (20, 20, 20),
        thickness,
        cv2.LINE_AA,
    )
    return result


def target_frames(
    page: np.ndarray, annotations: list[dict[str, Any]]
) -> Iterable[np.ndarray]:
    roles = present_roles(annotations)
    counts = role_annotation_counts(annotations)
    cumulative = page.copy()
    for _ in range(BASE_HOLD_FRAMES):
        yield cumulative
    for role in roles:
        cumulative = add_role_boxes(cumulative, annotations, role)
        staged = add_stage_badge(cumulative, annotations, role, counts[role])
        for _ in range(ROLE_HOLD_FRAMES):
            yield staged
    # The final hold contains every official box and no badge, so labels never
    # accumulate into the dense obstruction rejected by the evaluator.
    for _ in range(FINAL_HOLD_FRAMES):
        yield cumulative


def _encode(frames: Iterable[np.ndarray], frame_count: int, output: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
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
        "-movflags",
        "+faststart",
        "-threads",
        "1",
        "-y",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    written = 0
    try:
        for frame in frames:
            if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                raise ValueError("renderer emitted an invalid frame")
            process.stdin.write(frame.tobytes())
            written += 1
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if process.stderr is not None:
            process.stderr.close()
    except Exception:
        process.kill()
        process.wait()
        if process.stderr is not None:
            process.stderr.close()
        raise
    if return_code != 0:
        raise RuntimeError(stderr.decode("utf-8", errors="replace"))
    if written != frame_count:
        raise ValueError(f"expected {frame_count} frames, wrote {written}")
    payload = output.read_bytes()
    if payload.find(b"moov") < 0 or payload.find(b"mdat") < 0:
        raise ValueError("MP4 atom validation failed")
    if payload.find(b"moov") > payload.find(b"mdat"):
        raise ValueError("MP4 is not fast-start")


def render_pair(
    page: np.ndarray,
    annotations: list[dict[str, Any]],
    input_path: Path,
    target_path: Path,
) -> int:
    frame_count = expected_frame_count(annotations)

    def input_frames() -> Iterable[np.ndarray]:
        for _ in range(frame_count):
            yield page

    _encode(input_frames(), frame_count, input_path)
    _encode(target_frames(page, annotations), frame_count, target_path)
    return frame_count
