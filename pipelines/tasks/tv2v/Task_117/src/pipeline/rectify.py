"""Frame conversion, fisheye rectification, and H.264 video writing."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from .config import SOURCE_FRAME_SHAPE
from .sources import Calibration


def to_uint8_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim != 2:
        raise ValueError(
            f"Source frame must be single-channel, got shape {frame.shape}"
        )
    if frame.shape != SOURCE_FRAME_SHAPE:
        raise ValueError(
            f"Source frame must have shape {SOURCE_FRAME_SHAPE}, got {frame.shape}"
        )
    if frame.dtype != np.uint16:
        raise ValueError(f"Source frame must have dtype uint16, got {frame.dtype}")
    return (frame >> 8).astype(np.uint8)


def build_rectification_maps(
    calibration: Calibration,
    output_size: Tuple[int, int],
    target_focal_length: float,
):
    source_width, source_height = calibration.resolution
    output_width, output_height = output_size
    fx, fy, cx, cy = calibration.intrinsics
    source_k = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    scale = min(output_width / source_width, output_height / source_height)
    offset_x = (output_width - source_width * scale) / 2.0
    offset_y = (output_height - source_height * scale) / 2.0
    source_k[0, 0] *= scale
    source_k[1, 1] *= scale
    source_k[0, 2] = source_k[0, 2] * scale + offset_x
    source_k[1, 2] = source_k[1, 2] * scale + offset_y
    target_k = np.array(
        [
            [target_focal_length, 0.0, (output_width - 1) / 2.0],
            [0.0, target_focal_length, (output_height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.asarray(calibration.distortion_coeffs, dtype=np.float64)
    return cv2.fisheye.initUndistortRectifyMap(
        source_k,
        distortion,
        np.eye(3, dtype=np.float64),
        target_k,
        output_size,
        cv2.CV_16SC2,
    )


def fit_to_canvas(frame: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
    """Aspect-preserving resize with centered black padding."""
    output_width, output_height = output_size
    source_height, source_width = frame.shape[:2]
    scale = min(output_width / source_width, output_height / source_height)
    resized_width = max(1, round(source_width * scale))
    resized_height = max(1, round(source_height * scale))
    resized = cv2.resize(
        frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA
    )
    canvas = np.zeros((output_height, output_width), dtype=resized.dtype)
    x = (output_width - resized_width) // 2
    y = (output_height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def rectified_pairs(
    frames: Iterable[np.ndarray],
    calibration: Calibration,
    output_size: Tuple[int, int],
    target_focal_length: float,
):
    map1, map2 = build_rectification_maps(
        calibration, output_size, target_focal_length
    )
    for frame in frames:
        gray = to_uint8_gray(frame)
        source = fit_to_canvas(gray, output_size)
        target = cv2.remap(
            source,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        yield np.repeat(source[:, :, None], 3, axis=2), np.repeat(
            target[:, :, None], 3, axis=2
        )


def write_video_pair(
    pairs: Iterable[Tuple[np.ndarray, np.ndarray]],
    input_path: Path,
    target_path: Path,
    fps: float,
    output_size: Tuple[int, int],
) -> int:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    writers = []
    try:
        for path in (input_path, target_path):
            writer = imageio_ffmpeg.write_frames(
                str(path),
                output_size,
                fps=fps,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                output_params=["-movflags", "+faststart", "-crf", "18"],
            )
            writer.send(None)
            writers.append(writer)
        count = 0
        for source, target in pairs:
            writers[0].send(np.ascontiguousarray(source).tobytes())
            writers[1].send(np.ascontiguousarray(target).tobytes())
            count += 1
        if count == 0:
            raise ValueError("Cannot write an empty video pair")
        return count
    finally:
        for writer in writers:
            writer.close()
