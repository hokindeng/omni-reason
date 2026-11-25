"""Fixed metric TartanAir heatmap rendering and independent media audit."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import zip_longest
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from .source import Candidate

INPUT_SOURCE_MAE_MAX = 8.0
TARGET_EXPECTED_MAE_MAX = 12.0
TARGET_EXPECTED_MAE_MEAN_MAX = 8.0
INVALID_TARGET_INPUT_MAE_MAX = 10.0
VALID_TARGET_INPUT_MAE_MIN = 4.0


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != (640, 480):
            raise ValueError(f"unexpected TartanAir RGB geometry {image.size}: {path}")
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def read_depth(path: Path) -> np.ndarray:
    depth = np.load(path, allow_pickle=False)
    if depth.shape != (480, 640):
        raise ValueError(f"unexpected TartanAir depth geometry {depth.shape}: {path}")
    if depth.dtype.kind not in {"u", "i", "f"}:
        raise ValueError(f"TartanAir depth NPY is not numeric: {path}")
    return depth.astype(np.float32, copy=False)


def depth_heatmap(
    raw_depth: np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    """Map registered metric depth to the fixed task-wide near-red/far-blue palette."""
    if raw_depth.dtype.kind not in {"u", "i", "f"} or raw_depth.ndim != 2:
        raise ValueError("raw depth must be a single-channel numeric array")
    stops = np.asarray(config["palette_stops_m"], dtype=np.float32)
    colors = np.asarray(config["palette_colors_rgb"], dtype=np.float32)
    raw_metric = raw_depth.astype(np.float32, copy=False)
    depth_m = np.where(
        np.isfinite(raw_metric) & (raw_metric > 0),
        raw_metric,
        stops[0],
    )
    clamped = np.clip(depth_m, stops[0], stops[-1])
    output = np.empty((*raw_depth.shape, 3), dtype=np.float32)
    for channel in range(3):
        output[..., channel] = np.interp(
            clamped,
            stops,
            colors[:, channel],
        )
    return np.round(output).clip(0, 255).astype(np.uint8)


def overlay_depth(
    rgb: np.ndarray,
    raw_depth: np.ndarray,
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float | int]]:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB frame must be uint8 HxWx3")
    if raw_depth.shape != rgb.shape[:2]:
        raise ValueError("registered RGB and depth geometry must match")
    valid = np.isfinite(raw_depth) & (raw_depth > 0)
    output = rgb.copy()
    if valid.any():
        heatmap = depth_heatmap(raw_depth, config)
        alpha = float(config["overlay_opacity"])
        blended = (
            rgb[valid].astype(np.float32) * (1.0 - alpha)
            + heatmap[valid].astype(np.float32) * alpha
        )
        output[valid] = np.round(blended).clip(0, 255).astype(np.uint8)
    if not np.array_equal(output[~valid], rgb[~valid]):
        raise AssertionError("invalid-depth pixels must preserve source RGB")
    depth_m = raw_depth[valid].astype(np.float64)
    return output, {
        "valid_pixels": int(valid.sum()),
        "invalid_pixels": int((~valid).sum()),
        "valid_fraction": round(float(valid.mean()), 10),
        "valid_depth_p05_m": (
            round(float(np.quantile(depth_m, 0.05)), 6) if depth_m.size else 0.0
        ),
        "valid_depth_median_m": (
            round(float(np.median(depth_m)), 6) if depth_m.size else 0.0
        ),
        "valid_depth_p95_m": (
            round(float(np.quantile(depth_m, 0.95)), 6) if depth_m.size else 0.0
        ),
    }


def candidate_depth_stats(
    candidate: Candidate,
    config: dict[str, Any],
) -> dict[str, Any]:
    fractions: list[float] = []
    p05: list[float] = []
    medians: list[float] = []
    p95: list[float] = []
    for point in candidate.points:
        raw_depth = read_depth(point.depth_path)
        valid = np.isfinite(raw_depth) & (raw_depth > 0)
        fractions.append(float(valid.mean()))
        if valid.any():
            depth_m = raw_depth[valid].astype(np.float64)
            p05.append(float(np.quantile(depth_m, 0.05)))
            medians.append(float(np.median(depth_m)))
            p95.append(float(np.quantile(depth_m, 0.95)))
    if not medians:
        raise ValueError(
            f"candidate has no valid TartanAir depth: {candidate.sample_id}"
        )
    median_fraction = float(np.median(fractions))
    median_depth = float(np.median(medians))
    if median_fraction < 0.9:
        stratum = "invalid-depth-heavy"
    elif median_depth <= 5.0:
        stratum = "near-depth-heavy"
    elif median_depth >= 20.0:
        stratum = "far-depth-heavy"
    else:
        stratum = "mixed-depth"
    return {
        "stratum": stratum,
        "valid_pixel_fraction_min": round(min(fractions), 8),
        "valid_pixel_fraction_median": round(median_fraction, 8),
        "valid_pixel_fraction_max": round(max(fractions), 8),
        "valid_depth_p05_median_m": round(float(np.median(p05)), 6),
        "valid_depth_median_m": round(median_depth, 6),
        "valid_depth_p95_median_m": round(float(np.median(p95)), 6),
    }


def write_video(
    path: Path,
    frames: Iterable[np.ndarray],
    config: dict[str, Any],
) -> None:
    writer = imageio.get_writer(
        path,
        format="FFMPEG",
        mode="I",
        fps=config["fps"],
        codec=config["video_codec"],
        pixelformat=config["pixel_format"],
        macro_block_size=None,
        output_params=[
            "-crf",
            str(config["crf"]),
            "-preset",
            config["preset"],
            "-threads",
            str(config["threads"]),
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
        ffmpeg_log_level="error",
    )
    count = 0
    try:
        for frame in frames:
            writer.append_data(frame)
            count += 1
    finally:
        writer.close()
    if count == 0:
        raise ValueError("refusing to write an empty video")


def render_candidate_media(
    candidate: Candidate,
    config: dict[str, Any],
    *,
    input_path: Path,
    target_path: Path,
) -> None:
    def input_frames() -> Iterable[np.ndarray]:
        for point in candidate.points:
            yield read_rgb(point.rgb_path)

    def target_frames() -> Iterable[np.ndarray]:
        for point in candidate.points:
            rgb = read_rgb(point.rgb_path)
            depth = read_depth(point.depth_path)
            target, _ = overlay_depth(rgb, depth, config)
            yield target

    write_video(input_path, input_frames(), config)
    write_video(target_path, target_frames(), config)


def audit_sample_media(
    candidate: Candidate,
    config: dict[str, Any],
    sample_dir: Path,
) -> dict[str, Any]:
    input_reader = imageio.get_reader(sample_dir / "input_video.mp4")
    target_reader = imageio.get_reader(sample_dir / "target_video.mp4")
    sentinel = object()
    input_frame_mae: list[float] = []
    target_frame_mae: list[float] = []
    invalid_pair_mae: list[float] = []
    valid_pair_delta: list[float] = []
    try:
        decoded_pairs = zip_longest(
            iter(input_reader),
            iter(target_reader),
            fillvalue=sentinel,
        )
        for frame_index, (decoded_input, decoded_target) in enumerate(decoded_pairs):
            if decoded_input is sentinel or decoded_target is sentinel:
                raise ValueError("Input and Target frame counts differ")
            if frame_index >= len(candidate.points):
                raise ValueError("encoded media contains unexpected extra frames")
            point = candidate.points[frame_index]
            source_rgb = read_rgb(point.rgb_path)
            source_depth = read_depth(point.depth_path)
            expected_target, _ = overlay_depth(
                source_rgb,
                source_depth,
                config,
            )
            if decoded_input.shape != source_rgb.shape:
                raise ValueError("decoded Input geometry differs from source RGB")
            if decoded_target.shape != source_rgb.shape:
                raise ValueError("decoded Target geometry differs from source RGB")
            decoded_input_i16 = decoded_input.astype(np.int16)
            decoded_target_i16 = decoded_target.astype(np.int16)
            source_rgb_i16 = source_rgb.astype(np.int16)
            expected_target_i16 = expected_target.astype(np.int16)
            input_frame_mae.append(
                float(np.mean(np.abs(decoded_input_i16 - source_rgb_i16)))
            )
            target_frame_mae.append(
                float(np.mean(np.abs(decoded_target_i16 - expected_target_i16)))
            )
            valid = np.isfinite(source_depth) & (source_depth > 0)
            invalid = ~valid
            if invalid.any():
                invalid_pair_mae.append(
                    float(
                        np.mean(
                            np.abs(
                                decoded_target_i16[invalid] - decoded_input_i16[invalid]
                            )
                        )
                    )
                )
            if valid.any():
                valid_pair_delta.append(
                    float(
                        np.mean(
                            np.abs(decoded_target_i16[valid] - decoded_input_i16[valid])
                        )
                    )
                )
        if len(input_frame_mae) != len(candidate.points):
            raise ValueError("encoded frame count differs from candidate")
    finally:
        input_reader.close()
        target_reader.close()
    report = {
        "frame_count": len(input_frame_mae),
        "input_source_mae_max": round(max(input_frame_mae), 6),
        "input_source_mae_mean": round(float(np.mean(input_frame_mae)), 6),
        "target_expected_mae_max": round(max(target_frame_mae), 6),
        "target_expected_mae_mean": round(float(np.mean(target_frame_mae)), 6),
        "invalid_target_input_mae_max": round(
            max(invalid_pair_mae, default=0.0),
            6,
        ),
        "valid_target_input_mae_min": round(
            min(valid_pair_delta, default=0.0),
            6,
        ),
    }
    validate_media_audit_report(report)
    return report


def validate_media_audit_report(report: dict[str, Any]) -> None:
    """Apply the fixed decoded-media quality contract to measured metrics."""
    if report["input_source_mae_max"] > INPUT_SOURCE_MAE_MAX:
        raise ValueError("Input codec drift exceeds mean-absolute-error limit")
    if report["target_expected_mae_max"] > TARGET_EXPECTED_MAE_MAX:
        raise ValueError(
            "Target codec drift exceeds per-frame mean-absolute-error limit"
        )
    if report["target_expected_mae_mean"] > TARGET_EXPECTED_MAE_MEAN_MAX:
        raise ValueError(
            "Target codec drift exceeds whole-video mean-absolute-error limit"
        )
    if report["invalid_target_input_mae_max"] > INVALID_TARGET_INPUT_MAE_MAX:
        raise ValueError("invalid-depth areas do not preserve source appearance")
    if report["valid_target_input_mae_min"] < VALID_TARGET_INPUT_MAE_MIN:
        raise ValueError("valid-depth heatmap overlay is visually degenerate")
