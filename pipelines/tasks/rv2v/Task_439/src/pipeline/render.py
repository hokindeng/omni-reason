"""Deterministic H.264 encoding and overflow-status panel rendering."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import FPS
from .signals import OverflowSeries


@dataclass(frozen=True)
class RenderSummary:
    width: int
    height: int
    fps: float
    frames: int


class _Writer:
    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
            "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-threads", "1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-metadata", "creation_time=1970-01-01T00:00:00Z", "-movflags", "+faststart",
            str(path),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        error = self.process.stderr.read().decode("utf-8", errors="replace") if self.process.stderr else ""
        code = self.process.wait()
        if code:
            raise RuntimeError(f"ffmpeg failed ({code}): {error[-2000:]}")


def _text(frame: np.ndarray, value: str, point: tuple[int, int], scale: float = 0.43, color=(255, 255, 255), thickness: int = 1) -> None:
    cv2.putText(frame, value, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_hud(frame: np.ndarray, status: str) -> None:
    height, width = frame.shape[:2]
    top = height - 78
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, top), (width, height), (12, 18, 24), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0.0, frame)
    _text(frame, "SENSOR-ESTIMATED OVERFLOW STATUS", (12, top + 22), 0.45, (235, 245, 255), 1)
    levels = ("SAFE", "WATCH", "NEAR_FULL", "OVERFLOW")
    colors = {
        "SAFE": (90, 210, 105),
        "WATCH": (30, 205, 255),
        "NEAR_FULL": (20, 125, 255),
        "OVERFLOW": (40, 45, 240),
    }
    x_positions = (12, 153, 294, 465)
    widths = (126, 126, 156, 163)
    for level, x, box_width in zip(levels, x_positions, widths):
        active = level == status
        color = colors[level] if active else (65, 72, 78)
        cv2.rectangle(frame, (x, top + 34), (x + box_width, top + 67), color, -1)
        cv2.rectangle(frame, (x, top + 34), (x + box_width, top + 67), colors[level], 2)
        label = level.replace("_", " ")
        _text(frame, label, (x + 8, top + 56), 0.43, (15, 15, 15) if active else (215, 220, 225), 2 if active else 1)


def _draw_reference_legend(frame: np.ndarray) -> None:
    """Draw a fixed four-class legend with no active or time-varying state."""
    height, width = frame.shape[:2]
    top = height - 78
    cv2.rectangle(frame, (0, top), (width, height), (12, 18, 24), -1)
    _text(
        frame,
        "OVERFLOW STATUS CATEGORIES - STATIC REFERENCE",
        (12, top + 22),
        0.43,
        (235, 245, 255),
        1,
    )
    levels = ("SAFE", "WATCH", "NEAR_FULL", "OVERFLOW")
    colors = {
        "SAFE": (90, 210, 105),
        "WATCH": (30, 205, 255),
        "NEAR_FULL": (20, 125, 255),
        "OVERFLOW": (40, 45, 240),
    }
    x_positions = (12, 153, 294, 465)
    widths = (126, 126, 156, 163)
    for level, x, box_width in zip(levels, x_positions, widths):
        cv2.rectangle(
            frame,
            (x, top + 34),
            (x + box_width, top + 67),
            colors[level],
            -1,
        )
        label = level.replace("_", " ")
        _text(frame, label, (x + 8, top + 56), 0.43, (15, 15, 15), 2)


def render_pair(
    source_avi: Path,
    input_path: Path,
    target_path: Path,
    state: OverflowSeries,
) -> RenderSummary:
    capture = cv2.VideoCapture(str(source_avi))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (
        (width, height) != (640, 480)
        or abs(fps - FPS) > 1e-6
        or (reported_frames > 0 and reported_frames != len(state.status))
    ):
        capture.release()
        raise ValueError(
            f"source video contract mismatch: {width}x{height}@{fps}, "
            f"reported_frames={reported_frames}"
        )
    input_writer, target_writer = _Writer(input_path, width, height, fps), _Writer(target_path, width, height, fps)
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            input_writer.write(frame)
            target = frame.copy()
            _draw_hud(target, state.status[frames])
            target_writer.write(target)
            frames += 1
    finally:
        capture.release()
        input_writer.close()
        target_writer.close()
    if frames != len(state.status):
        raise ValueError(f"decoded {frames} frames, expected {len(state.status)}")
    return RenderSummary(width, height, fps, frames)


def render_reference(
    source_avi: Path,
    reference_path: Path,
) -> RenderSummary:
    """Render a different trial with a fixed, non-answer-bearing legend."""
    capture = cv2.VideoCapture(str(source_avi))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (
        (width, height) != (640, 480)
        or abs(fps - FPS) > 1e-6
        or reported_frames == 0
    ):
        capture.release()
        raise ValueError(
            f"reference source contract mismatch: {width}x{height}@{fps}, "
            f"reported_frames={reported_frames}"
        )
    writer = _Writer(reference_path, width, height, fps)
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            _draw_reference_legend(frame)
            writer.write(frame)
            frames += 1
    finally:
        capture.release()
        writer.close()
    if frames == 0 or (reported_frames > 0 and frames != reported_frames):
        raise ValueError(
            f"decoded {frames} reference frames, expected {reported_frames}"
        )
    return RenderSummary(width, height, fps, frames)
