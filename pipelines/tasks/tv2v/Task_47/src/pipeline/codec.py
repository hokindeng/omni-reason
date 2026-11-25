"""Depth visualization and video writers."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import MAX_DEPTH_MM


def encode_depth_rgb(depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth_m, dtype=np.float64)
    valid_mask = np.asarray(valid, dtype=bool)
    if depth.ndim != 2 or valid_mask.shape != depth.shape:
        raise ValueError("depth and valid mask must have the same HxW shape")
    if np.any(valid_mask & ~np.isfinite(depth)):
        raise ValueError("valid depth contains non-finite values")
    quantized = np.zeros(depth.shape, dtype=np.uint32)
    rounded = np.rint(depth[valid_mask] * 1000.0)
    if np.any(rounded < 1) or np.any(rounded > MAX_DEPTH_MM):
        raise ValueError("valid depth is outside the uint24 millimeter range")
    quantized[valid_mask] = rounded.astype(np.uint32)
    return np.stack(
        (
            (quantized >> 16) & 255,
            (quantized >> 8) & 255,
            quantized & 255,
        ),
        axis=-1,
    ).astype(np.uint8)


def decode_depth_rgb(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(rgb, dtype=np.uint8)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("encoded depth must be HxWx3 RGB")
    q = (
        (value[..., 0].astype(np.uint32) << 16)
        | (value[..., 1].astype(np.uint32) << 8)
        | value[..., 2].astype(np.uint32)
    )
    return q.astype(np.float64) / 1000.0, q != 0


def render_depth_visualization(
    depth_m: np.ndarray,
    valid: np.ndarray,
    minimum_valid_depth_mm: int,
    maximum_valid_depth_mm: int,
) -> np.ndarray:
    """Render the task-wide near-to-far TURBO legend in browser-safe RGB."""
    depth = np.asarray(depth_m, dtype=np.float64)
    valid_mask = np.asarray(valid, dtype=bool)
    if depth.ndim != 2 or valid_mask.shape != depth.shape:
        raise ValueError("depth and valid mask must have the same HxW shape")
    if minimum_valid_depth_mm < 1 or maximum_valid_depth_mm < minimum_valid_depth_mm:
        raise ValueError("invalid per-clip depth range")
    if np.any(valid_mask & ~np.isfinite(depth)):
        raise ValueError("valid depth contains non-finite values")
    minimum_m = minimum_valid_depth_mm / 1000.0
    maximum_m = maximum_valid_depth_mm / 1000.0
    normalized = np.zeros(depth.shape, dtype=np.float64)
    if maximum_m > minimum_m:
        normalized[valid_mask] = (
            np.log(depth[valid_mask]) - np.log(minimum_m)
        ) / (np.log(maximum_m) - np.log(minimum_m))
    normalized = np.clip(normalized, 0.0, 1.0)
    # OpenCV TURBO uses blue at 0 and red at 255, matching the Prompt legend.
    bgr = cv2.applyColorMap(
        np.rint(normalized * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~valid_mask] = 0
    return rgb


class FfmpegWriter:
    def __init__(
        self,
        destination: Path,
        width: int,
        height: int,
        fps: float,
        *,
        target: bool,
    ) -> None:
        self.destination = destination
        self.width = width
        self.height = height
        self.fps = fps
        codec = (
            ["-c:v", "libx264rgb", "-crf", "0", "-preset", "medium", "-pix_fmt", "rgb24"]
            if target
            else ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"]
        )
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                f"{width}x{height}",
                "-r",
                f"{fps:.12g}",
                "-i",
                "-",
                "-an",
                *codec,
                "-movflags",
                "+faststart",
                str(destination),
            ],
            stdin=subprocess.PIPE,
        )
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")

    def write(self, frame: np.ndarray) -> None:
        value = np.asarray(frame, dtype=np.uint8)
        if value.shape != (self.height, self.width, 3):
            raise ValueError(f"unexpected frame shape {value.shape}")
        self.process.stdin.write(np.ascontiguousarray(value).tobytes())

    def close(self) -> None:
        self.process.stdin.close()
        return_code = self.process.wait()
        if return_code:
            raise RuntimeError(f"ffmpeg failed with exit code {return_code}")


def probe_video(path: Path) -> dict[str, object]:
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )["streams"][0]


def validate_lossless_target(
    path: Path,
    expected_sha256: str,
    expected_frame_count: int,
) -> None:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open target video: {path}")
    index = 0
    digest = hashlib.sha256()
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if index >= expected_frame_count:
            raise ValueError("target has extra decoded frames")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        digest.update(np.ascontiguousarray(rgb).tobytes())
        index += 1
    capture.release()
    if index != expected_frame_count:
        raise ValueError(f"target decoded {index} frames, expected {expected_frame_count}")
    if digest.hexdigest() != expected_sha256:
        raise ValueError("target decoded RGB24 SHA-256 does not match encoded depth frames")


def depth_video_statistics(path: Path) -> dict[str, int | None]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open target video: {path}")
    valid_pixels = 0
    invalid_pixels = 0
    minimum: int | None = None
    maximum: int | None = None
    frames = 0
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        q = (
            (rgb[..., 0].astype(np.uint32) << 16)
            | (rgb[..., 1].astype(np.uint32) << 8)
            | rgb[..., 2].astype(np.uint32)
        )
        positive = q[q > 0]
        if positive.size:
            observed_minimum = int(positive.min())
            observed_maximum = int(positive.max())
            minimum = (
                observed_minimum if minimum is None else min(minimum, observed_minimum)
            )
            maximum = (
                observed_maximum if maximum is None else max(maximum, observed_maximum)
            )
        valid_pixels += int(positive.size)
        invalid_pixels += int(q.size - positive.size)
        frames += 1
    capture.release()
    return {
        "num_frames": frames,
        "minimum_valid_depth_mm": minimum,
        "maximum_valid_depth_mm": maximum,
        "valid_pixel_count": valid_pixels,
        "invalid_pixel_count": invalid_pixels,
    }
