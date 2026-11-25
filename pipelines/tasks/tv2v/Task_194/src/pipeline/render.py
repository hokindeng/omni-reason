"""Deterministic frame resizing, box rasterization, and MP4 encoding."""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Sequence

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig
from .corruption import Box


def output_geometry(
    source_width: int, source_height: int, output_height: int = 512
) -> tuple[int, int]:
    if source_width <= 0 or source_height <= 0 or output_height <= 0:
        raise ValueError("frame dimensions must be positive")
    output_width = max(
        1, int(math.floor(source_width * output_height / source_height + 0.5))
    )
    return output_width, output_height


def line_width(output_width: int, output_height: int) -> int:
    return max(2, int(math.floor(0.006 * min(output_width, output_height) + 0.5)))


def resize_rgb(
    image: Image.Image, config: PipelineConfig = DEFAULT_CONFIG
) -> np.ndarray:
    if image.width <= 0 or image.height <= 0:
        raise ValueError("source image dimensions must be positive")
    output_width, output_height = output_geometry(
        image.width, image.height, config.output_height
    )
    if config.resize_resample != "lanczos":
        raise ValueError(f"unsupported frozen resample mode: {config.resize_resample}")
    resized = image.convert("RGB").resize(
        (output_width, output_height), resample=Image.Resampling.LANCZOS
    )
    array = np.asarray(resized, dtype=np.uint8)
    if array.shape != (output_height, output_width, 3):
        raise AssertionError("unexpected resized RGB shape")
    return np.ascontiguousarray(array)


def scale_box(
    box: Box,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
) -> Box:
    scale_x = output_width / source_width
    scale_y = output_height / source_height
    return Box(
        box.x * scale_x,
        box.y * scale_y,
        box.width * scale_x,
        box.height * scale_y,
    )


def outline_mask(
    box: Box | None, width: int, height: int, thickness: int
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.bool_)
    if box is None:
        return mask
    box.validate()
    x0_float = max(0.0, min(float(width), box.x))
    y0_float = max(0.0, min(float(height), box.y))
    x1_float = max(0.0, min(float(width), box.x + box.width))
    y1_float = max(0.0, min(float(height), box.y + box.height))
    if x1_float <= x0_float or y1_float <= y0_float:
        return mask
    x0 = max(0, min(width - 1, math.floor(x0_float)))
    y0 = max(0, min(height - 1, math.floor(y0_float)))
    x1 = max(0, min(width - 1, math.ceil(x1_float) - 1))
    y1 = max(0, min(height - 1, math.ceil(y1_float) - 1))
    if x1 < x0 or y1 < y0:
        return mask
    effective = min(thickness, x1 - x0 + 1, y1 - y0 + 1)
    mask[y0 : y0 + effective, x0 : x1 + 1] = True
    mask[y1 - effective + 1 : y1 + 1, x0 : x1 + 1] = True
    mask[y0 : y1 + 1, x0 : x0 + effective] = True
    mask[y0 : y1 + 1, x1 - effective + 1 : x1 + 1] = True
    return mask


def render_outline(
    base_rgb: np.ndarray, box: Box | None, color: tuple[int, int, int], thickness: int
) -> tuple[np.ndarray, np.ndarray]:
    if base_rgb.ndim != 3 or base_rgb.shape[2] != 3 or base_rgb.dtype != np.uint8:
        raise ValueError("base_rgb must be uint8 HxWx3")
    height, width, _ = base_rgb.shape
    mask = outline_mask(box, width, height, thickness)
    rendered = base_rgb.copy()
    rendered[mask] = np.asarray(color, dtype=np.uint8)
    return rendered, mask


def render_pair_frames(
    base_frames: Sequence[np.ndarray],
    input_boxes: Sequence[Box | None],
    target_boxes: Sequence[Box],
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    if not (
        len(base_frames)
        == len(input_boxes)
        == len(target_boxes)
        == config.output_frames
    ):
        raise ValueError("base/input/target sequences must contain exactly 60 frames")
    shape = base_frames[0].shape
    if any(frame.shape != shape for frame in base_frames):
        raise ValueError("all resized source frames must have identical geometry")
    height, width, _ = shape
    thickness = line_width(width, height)
    input_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    union_masks: list[np.ndarray] = []
    for base, input_box, target_box in zip(
        base_frames, input_boxes, target_boxes, strict=True
    ):
        input_frame, input_mask = render_outline(
            base, input_box, config.box_color_rgb, thickness
        )
        target_frame, target_mask = render_outline(
            base, target_box, config.box_color_rgb, thickness
        )
        input_frames.append(input_frame)
        target_frames.append(target_frame)
        union_masks.append(np.logical_or(input_mask, target_mask))
    return input_frames, target_frames, union_masks


def ffmpeg_executable() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_mp4(
    frames: Sequence[np.ndarray],
    output_path: Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if len(frames) != config.output_frames:
        raise ValueError(f"expected {config.output_frames} frames")
    height, width, channels = frames[0].shape
    if channels != 3 or frames[0].dtype != np.uint8:
        raise ValueError("frames must be uint8 RGB")
    if any(
        frame.shape != (height, width, 3) or frame.dtype != np.uint8 for frame in frames
    ):
        raise ValueError("all frames must have identical uint8 RGB geometry")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_executable(),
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
        str(config.output_fps),
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-vf",
        f"scale=out_color_matrix={config.codec_color_space}:out_range=tv",
        "-c:v",
        config.codec,
        "-preset",
        config.codec_preset,
        "-crf",
        str(config.codec_crf),
        "-pix_fmt",
        config.codec_pixel_format,
        "-threads",
        "1",
        "-bf",
        "0",
        "-g",
        str(config.output_frames),
        "-keyint_min",
        str(config.output_frames),
        "-sc_threshold",
        "0",
        "-flags",
        "+bitexact",
        "-fflags",
        "+bitexact",
        "-color_primaries",
        config.codec_color_space,
        "-color_trc",
        config.codec_color_space,
        "-colorspace",
        config.codec_color_space,
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "10000",
        str(output_path),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        if process.stderr is not None:
            process.stderr.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        if process.stderr is not None and not process.stderr.closed:
            process.stderr.close()
        output_path.unlink(missing_ok=True)
        raise
    if return_code != 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg encode failed: {stderr.decode('utf-8', errors='replace')}"
        )
    if not output_path.is_file() or output_path.stat().st_size <= 0:
        raise RuntimeError("ffmpeg produced no output")


def decode_mp4_rgb(
    path: Path, width: int, height: int, num_frames: int
) -> list[np.ndarray]:
    command = [
        ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    frame_bytes = width * height * 3
    expected = frame_bytes * num_frames
    if len(result.stdout) != expected:
        raise RuntimeError(
            f"decoded byte count mismatch for {path}: expected {expected}, got {len(result.stdout)}"
        )
    array = np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        num_frames, height, width, 3
    )
    return [np.ascontiguousarray(frame) for frame in array]


def validate_decoded_pair(
    input_path: Path,
    target_path: Path,
    expected_input: Sequence[np.ndarray],
    expected_target: Sequence[np.ndarray],
    union_masks: Sequence[np.ndarray],
    *,
    codec_tolerance: int = 3,
) -> dict[str, int | bool]:
    height, width, _ = expected_input[0].shape
    frame_count = len(expected_input)
    decoded_input = decode_mp4_rgb(input_path, width, height, frame_count)
    decoded_target = decode_mp4_rgb(target_path, width, height, frame_count)
    max_input_error = 0
    max_target_error = 0
    background_mismatch_pixels = 0
    for index in range(frame_count):
        input_delta = np.abs(
            decoded_input[index].astype(np.int16)
            - expected_input[index].astype(np.int16)
        )
        target_delta = np.abs(
            decoded_target[index].astype(np.int16)
            - expected_target[index].astype(np.int16)
        )
        max_input_error = max(max_input_error, int(input_delta.max()))
        max_target_error = max(max_target_error, int(target_delta.max()))
        outside = np.logical_not(union_masks[index])
        unequal = np.any(decoded_input[index] != decoded_target[index], axis=2)
        background_mismatch_pixels += int(
            np.count_nonzero(np.logical_and(outside, unequal))
        )
    if max_input_error > codec_tolerance or max_target_error > codec_tolerance:
        raise ValueError(
            f"decoded codec error exceeds {codec_tolerance}: input={max_input_error}, "
            f"target={max_target_error}"
        )
    if background_mismatch_pixels:
        raise ValueError(
            f"decoded Input/Target differ on {background_mismatch_pixels} non-box pixels"
        )
    return {
        "valid": True,
        "max_input_rgb_error": max_input_error,
        "max_target_rgb_error": max_target_error,
        "background_mismatch_pixels": background_mismatch_pixels,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
