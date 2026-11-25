"""Frame-aligned official-mask overlay rendering."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    CONTOUR_THICKNESS,
    LABEL_FONT_SCALE_AT_720P,
    LABEL_FONT_SCALE_MAX,
    LABEL_FONT_SCALE_MIN,
    LABEL_HORIZONTAL_PADDING,
    LABEL_MARGIN,
    LABEL_VERTICAL_PADDING,
    MASK_THRESHOLD,
    OVERLAY_ALPHA,
    OVERLAY_COLOR_RGB,
)


class RenderError(ValueError):
    """Raised when paired media or encoded Target violates the task contract."""


@dataclass(frozen=True)
class RenderStats:
    """Observed facts from a complete source/mask render."""

    width: int
    height: int
    fps: float
    frame_count: int
    nonempty_mask_frames: int
    empty_mask_frames: int
    mask_coverage_mean: float
    mask_coverage_max: float


def _label_style(
    width: int, height: int, method_label: str
) -> tuple[str, float, int, int, int, int]:
    """Return a large, deterministic label style that still fits the frame."""

    text = f"MANIPULATION: {method_label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    desired_scale = max(
        LABEL_FONT_SCALE_MIN,
        min(
            LABEL_FONT_SCALE_MAX,
            min(width, height) / 720.0 * LABEL_FONT_SCALE_AT_720P,
        ),
    )
    desired_thickness = max(2, round(desired_scale * 2))
    (desired_width, _), _ = cv2.getTextSize(
        text, font, desired_scale, desired_thickness
    )
    available_width = max(
        1,
        width - (2 * LABEL_MARGIN) - (2 * LABEL_HORIZONTAL_PADDING),
    )
    font_scale = min(
        desired_scale,
        desired_scale * available_width / max(1, desired_width),
    )
    thickness = max(2, round(font_scale * 2))
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    return text, font_scale, thickness, text_width, text_height, baseline


def label_panel_bounds(
    width: int, height: int, method_label: str
) -> tuple[int, int, int, int]:
    """Return the deterministic inclusive label-panel rectangle."""

    _, _, _, text_width, text_height, baseline = _label_style(
        width, height, method_label
    )
    x0 = min(LABEL_MARGIN, max(0, width - 2))
    y0 = min(LABEL_MARGIN, max(0, height - 2))
    x1 = min(width - 1, x0 + text_width + (2 * LABEL_HORIZONTAL_PADDING))
    y1 = min(
        height - 1,
        y0 + text_height + baseline + (2 * LABEL_VERTICAL_PADDING),
    )
    return x0, y0, x1, y1


def _draw_label(frame: np.ndarray, method_label: str) -> None:
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = label_panel_bounds(width, height, method_label)
    color_bgr = tuple(reversed(OVERLAY_COLOR_RGB))
    cv2.rectangle(frame, (x0, y0), (x1, y1), (16, 16, 16), thickness=-1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color_bgr, thickness=2)
    text, font_scale, thickness, _, text_height, _ = _label_style(
        width, height, method_label
    )
    cv2.putText(
        frame,
        text,
        (
            x0 + LABEL_HORIZONTAL_PADDING,
            y0 + LABEL_VERTICAL_PADDING + text_height,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _encoder_command(output_path: Path, *, width: int, height: int, fps: float) -> list[str]:
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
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
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-metadata",
        "creation_time=1970-01-01T00:00:00Z",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def normalize_input_video(input_video: Path, output_path: Path) -> int:
    """Create the canonical H.264/yuv420p Input without changing its frames."""

    input_path = Path(input_video)
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite normalized Input: {output}")
    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        raise RenderError(f"could not open Input video: {input_path}")
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(video.get(cv2.CAP_PROP_FPS))
    declared_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(width, height, fps, declared_frames) <= 0:
        video.release()
        raise RenderError("Input video has invalid media metadata")

    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        _encoder_command(output, width=width, height=height, fps=fps),
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdin is None or process.stderr is None:
        video.release()
        process.kill()
        raise RenderError("could not open FFmpeg pipes for normalized Input")

    frame_count = 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise RenderError(
                    f"Input frame geometry changed at frame {frame_count}"
                )
            process.stdin.write(frame.tobytes())
            frame_count += 1
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
        if return_code != 0:
            raise RenderError(
                f"Input FFmpeg failed with exit {return_code}: {stderr.strip()}"
            )
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        if output.exists():
            output.unlink()
        raise
    finally:
        video.release()

    if frame_count == 0 or frame_count != declared_frames:
        if output.exists():
            output.unlink()
        raise RenderError(
            f"normalized {frame_count} Input frames, expected {declared_frames}"
        )
    return frame_count


def render_overlay(
    input_video: Path,
    mask_video: Path,
    output_path: Path,
    *,
    method_label: str,
) -> RenderStats:
    """Render one complete video/mask pair without changing timing or geometry."""

    input_path = Path(input_video)
    mask_path = Path(mask_video)
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite rendered Target: {output}")
    video = cv2.VideoCapture(str(input_path))
    mask = cv2.VideoCapture(str(mask_path))
    if not video.isOpened() or not mask.isOpened():
        video.release()
        mask.release()
        raise RenderError("could not open paired video and mask")

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(video.get(cv2.CAP_PROP_FPS))
    video_declared_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    mask_width = int(mask.get(cv2.CAP_PROP_FRAME_WIDTH))
    mask_height = int(mask.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mask_fps = float(mask.get(cv2.CAP_PROP_FPS))
    mask_declared_frames = int(mask.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(width, height, fps, video_declared_frames) <= 0:
        video.release()
        mask.release()
        raise RenderError("input video has invalid media metadata")
    if (width, height) != (mask_width, mask_height):
        video.release()
        mask.release()
        raise RenderError("input and mask geometry differ")
    if abs(fps - mask_fps) > 0.01:
        video.release()
        mask.release()
        raise RenderError("input and mask FPS differ")
    if video_declared_frames != mask_declared_frames:
        video.release()
        mask.release()
        raise RenderError("input and mask declared frame counts differ")

    output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        _encoder_command(output, width=width, height=height, fps=fps),
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdin is None or process.stderr is None:
        video.release()
        mask.release()
        process.kill()
        raise RenderError("could not open FFmpeg pipes")

    frame_count = 0
    nonempty = 0
    coverage_sum = 0.0
    coverage_max = 0.0
    color_bgr = np.asarray(tuple(reversed(OVERLAY_COLOR_RGB)), dtype=np.float32)
    try:
        while True:
            video_ok, frame = video.read()
            mask_ok, mask_frame = mask.read()
            if not video_ok and not mask_ok:
                break
            if video_ok != mask_ok:
                raise RenderError(
                    f"input/mask decode length differs at frame {frame_count}"
                )
            if frame.shape[:2] != mask_frame.shape[:2]:
                raise RenderError(f"input/mask shape differs at frame {frame_count}")
            gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
            binary = gray >= MASK_THRESHOLD
            coverage = float(np.count_nonzero(binary)) / float(binary.size)
            coverage_sum += coverage
            coverage_max = max(coverage_max, coverage)
            target = frame.copy()
            if coverage > 0:
                nonempty += 1
                source_pixels = target[binary].astype(np.float32)
                blended = (
                    source_pixels * (1.0 - OVERLAY_ALPHA)
                    + color_bgr * OVERLAY_ALPHA
                )
                target[binary] = np.rint(blended).clip(0, 255).astype(np.uint8)
                contours, _ = cv2.findContours(
                    binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(
                    target,
                    contours,
                    -1,
                    tuple(int(value) for value in color_bgr),
                    CONTOUR_THICKNESS,
                    cv2.LINE_AA,
                )
            _draw_label(target, method_label)
            process.stdin.write(target.tobytes())
            frame_count += 1
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
        if return_code != 0:
            raise RenderError(f"FFmpeg failed with exit {return_code}: {stderr.strip()}")
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        if output.exists():
            output.unlink()
        raise
    finally:
        video.release()
        mask.release()

    if frame_count == 0 or frame_count != video_declared_frames:
        if output.exists():
            output.unlink()
        raise RenderError(
            f"decoded {frame_count} frames, expected {video_declared_frames}"
        )
    return RenderStats(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        nonempty_mask_frames=nonempty,
        empty_mask_frames=frame_count - nonempty,
        mask_coverage_mean=coverage_sum / frame_count,
        mask_coverage_max=coverage_max,
    )
