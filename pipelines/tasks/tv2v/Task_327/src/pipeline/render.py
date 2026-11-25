"""Deterministic HDR input and diffuse-reflectance target rendering."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .config import (
    BRIGHTNESS_PERCENTILE,
    BRIGHTNESS_WEIGHTS,
    DESIRED_BRIGHTNESS,
    FPS,
    INPUT_GAMMA,
    OUTPUT_SIZE,
    SOURCE_SIZE,
)
from .sources import RawFrame

@dataclass(frozen=True)
class RenderStats:
    exposure_scale: float
    source_valid_pixel_percent: float
    target_valid_pixel_percent: float
    input_clipped_channel_percent_mean: float
    input_clipped_channel_percent_max: float
    target_out_of_range_channel_percent: float


class UnusableWindowError(ValueError):
    """The source window cannot produce an informative aligned pair."""


def _validate_raw_frame(frame: RawFrame) -> None:
    source_width, source_height = SOURCE_SIZE
    expected_rgb = (source_height, source_width, 3)
    if frame.color.shape != expected_rgb:
        raise ValueError(f"unexpected color shape: {frame.color.shape}")
    if frame.diffuse_reflectance.shape != expected_rgb:
        raise ValueError(
            "unexpected diffuse_reflectance shape: "
            f"{frame.diffuse_reflectance.shape}"
        )
    if frame.render_entity_id.shape != (source_height, source_width):
        raise ValueError(
            f"unexpected render_entity_id shape: {frame.render_entity_id.shape}"
        )


def _exposure_scale(frames: list[RawFrame]) -> float:
    brightness_values = []
    weights = np.asarray(BRIGHTNESS_WEIGHTS, dtype=np.float32)
    for frame in frames:
        valid = (frame.render_entity_id != -1) & np.isfinite(frame.color).all(axis=2)
        brightness = np.asarray(frame.color, dtype=np.float32) @ weights
        brightness_values.append(brightness[valid])
    if not brightness_values or sum(value.size for value in brightness_values) == 0:
        raise UnusableWindowError("window contains no valid HDR pixels")
    percentile = float(
        np.percentile(np.concatenate(brightness_values), BRIGHTNESS_PERCENTILE)
    )
    if not np.isfinite(percentile) or percentile <= 0:
        raise UnusableWindowError("window has invalid 90th-percentile brightness")
    desired_linear = DESIRED_BRIGHTNESS ** (1.0 / INPUT_GAMMA)
    return desired_linear / percentile


def _tone_map(color: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    finite = np.where(np.isfinite(color), color, 0.0).astype(np.float32)
    scaled = finite * np.float32(scale)
    clipped = scaled > 1.0
    encoded = np.power(np.clip(scaled, 0.0, 1.0), INPUT_GAMMA)
    rgb = np.rint(encoded * 255.0).astype(np.uint8)
    resized = np.asarray(
        Image.fromarray(rgb).resize(OUTPUT_SIZE, Image.Resampling.BOX)
    )
    return resized, clipped


def _encode_reflectance(
    reflectance: np.ndarray, render_entity_id: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    source = np.asarray(reflectance, dtype=np.float32)
    finite = np.isfinite(source).all(axis=2)
    valid = (render_entity_id != -1) & finite
    if not valid.any():
        raise UnusableWindowError("window frame has no valid diffuse reflectance")
    out_of_range = valid[..., None] & ((source < 0.0) | (source > 1.0))
    denominator = int(valid.sum()) * 3
    out_of_range_percent = 100.0 * int(out_of_range.sum()) / denominator
    encoded_source = np.zeros_like(source, dtype=np.uint8)
    encoded_source[valid] = np.rint(
        np.clip(source[valid], 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    encoded = np.array(
        Image.fromarray(encoded_source).resize(
            OUTPUT_SIZE, Image.Resampling.BOX
        ),
        copy=True,
    )
    resized_valid = np.asarray(
        Image.fromarray(valid.astype(np.uint8) * 255).resize(
            OUTPUT_SIZE, Image.Resampling.NEAREST
        )
    ) != 0
    encoded[~resized_valid] = 0
    return encoded, resized_valid, out_of_range_percent


def render_window(
    frames: list[RawFrame],
) -> tuple[list[np.ndarray], list[np.ndarray], RenderStats]:
    if not frames:
        raise ValueError("cannot render an empty window")
    for frame in frames:
        _validate_raw_frame(frame)
    scale = _exposure_scale(frames)
    input_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    source_valid = source_total = target_valid = target_total = 0
    input_clipped_percentages = []
    target_out_of_range_percentages = []
    for frame in frames:
        source_mask = (
            (frame.render_entity_id != -1)
            & np.isfinite(frame.color).all(axis=2)
        )
        if not source_mask.any():
            raise UnusableWindowError("window frame has no valid HDR pixels")
        source_valid += int(source_mask.sum())
        source_total += int(source_mask.size)
        input_frame, clipped = _tone_map(frame.color, scale)
        input_clipped_percentages.append(
            float(clipped[source_mask].mean() * 100.0)
        )
        target_frame, target_mask, target_out_of_range = _encode_reflectance(
            frame.diffuse_reflectance, frame.render_entity_id
        )
        if float(target_frame.std()) < 0.5:
            raise UnusableWindowError(
                "window contains blank diffuse-reflectance frame"
            )
        target_valid += int(target_mask.sum())
        target_total += int(target_mask.size)
        target_out_of_range_percentages.append(target_out_of_range)
        input_frames.append(input_frame)
        target_frames.append(target_frame)
    return input_frames, target_frames, RenderStats(
        exposure_scale=scale,
        source_valid_pixel_percent=100.0 * source_valid / source_total,
        target_valid_pixel_percent=100.0 * target_valid / target_total,
        input_clipped_channel_percent_mean=float(
            np.mean(input_clipped_percentages)
        ),
        input_clipped_channel_percent_max=float(np.max(input_clipped_percentages)),
        target_out_of_range_channel_percent=float(
            np.mean(target_out_of_range_percentages)
        ),
    )


def _writer(path: Path, pixel_format: str, crf: int):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        OUTPUT_SIZE,
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out=pixel_format,
        output_params=[
            "-movflags",
            "+faststart",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-threads",
            "1",
        ],
    )
    writer.send(None)
    return writer


def write_video_pair(
    input_frames: Iterable[np.ndarray],
    target_frames: Iterable[np.ndarray],
    input_path: Path,
    target_path: Path,
) -> int:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    writers = []
    count = 0
    try:
        input_writer = _writer(input_path, "yuv444p", 18)
        writers.append(input_writer)
        target_writer = _writer(target_path, "yuv444p", 10)
        writers.append(target_writer)
        for input_frame, target_frame in zip(
            input_frames, target_frames, strict=True
        ):
            expected_shape = (OUTPUT_SIZE[1], OUTPUT_SIZE[0], 3)
            if (
                input_frame.shape != expected_shape
                or target_frame.shape != expected_shape
                or input_frame.dtype != np.uint8
                or target_frame.dtype != np.uint8
            ):
                raise ValueError("video frames violate the RGB frame contract")
            input_writer.send(np.ascontiguousarray(input_frame).tobytes())
            target_writer.send(np.ascontiguousarray(target_frame).tobytes())
            count += 1
    finally:
        for writer in writers:
            writer.close()
    if count == 0:
        raise ValueError("cannot write an empty video pair")
    return count
