"""Deterministic SAR/optical rendering and synthetic-cloud generation."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    FPS,
    FRAME_COUNT,
    HEIGHT,
    INPUT_WIDTH,
    MAX_REGISTRATION_OFFSET_PIXELS,
    MAX_REGISTRATION_RESOLUTION_RELATIVE_DIFFERENCE,
    PATCH_SIZE,
    SYNTHETIC_CLOUD_RECIPE,
    SYNTHETIC_CLOUD_TARGET_FRACTIONS,
    TARGET_WIDTH,
)
from .source import SEN12MSTestSource, Selection


def registration_geometry(
    s1_profile: dict[str, Any], s2_profile: dict[str, Any]
) -> dict[str, Any]:
    if not s1_profile["crs"] or s1_profile["crs"] != s2_profile["crs"]:
        raise ValueError("S1/S2 CRS mismatch")
    s1_transform = s1_profile["transform"]
    s2_transform = s2_profile["transform"]
    for index in (1, 3):
        if not np.isclose(
            s1_transform[index],
            s2_transform[index],
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("S1/S2 raster rotation mismatch")
    x_resolution = abs(s2_transform[0])
    y_resolution = abs(s2_transform[4])
    if x_resolution == 0.0 or y_resolution == 0.0:
        raise ValueError("S1/S2 raster resolution is invalid")
    resolution_differences = [
        abs(abs(s1_transform[0]) - x_resolution) / x_resolution,
        abs(abs(s1_transform[4]) - y_resolution) / y_resolution,
    ]
    if max(resolution_differences) > MAX_REGISTRATION_RESOLUTION_RELATIVE_DIFFERENCE:
        raise ValueError(
            f"S1/S2 resolution difference exceeds tolerance: {resolution_differences}"
        )
    offsets = [
        abs(s1_transform[2] - s2_transform[2]) / x_resolution,
        abs(s1_transform[5] - s2_transform[5]) / y_resolution,
    ]
    if max(offsets) > MAX_REGISTRATION_OFFSET_PIXELS:
        raise ValueError(f"S1/S2 origin offset exceeds one pixel: {offsets}")
    return {
        "s1": s1_profile,
        "s2": s2_profile,
        "resolution_relative_difference_xy": [
            round(item, 10) for item in resolution_differences
        ],
        "origin_offset_pixels_xy": [round(item, 8) for item in offsets],
    }


def sentinel2_true_color(s2: np.ndarray) -> np.ndarray:
    value = np.asarray(s2, dtype=np.float32)
    if value.shape != (13, PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"unexpected Sentinel-2 tensor: {value.shape}")
    rgb = np.moveaxis(value[[3, 2, 1]], 0, -1)
    rgb = np.clip(rgb / 3000.0, 0.0, 1.0)
    rgb = np.power(rgb, 0.62)
    return np.rint(rgb * 255.0).astype(np.uint8)


def sentinel1_false_color(s1: np.ndarray) -> np.ndarray:
    value = np.asarray(s1, dtype=np.float32)
    if value.shape != (2, PATCH_SIZE, PATCH_SIZE):
        raise ValueError(f"unexpected Sentinel-1 tensor: {value.shape}")
    vv = np.clip((value[0] + 25.0) / 25.0, 0.0, 1.0)
    vh = np.clip((value[1] + 32.5) / 32.5, 0.0, 1.0)
    rgb = np.stack((vv, 0.55 * vv + 0.45 * vh, vh), axis=-1)
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 0.8)
    return np.rint(rgb * 255.0).astype(np.uint8)


def cloud_seed(source_id: str, time_index: int) -> int:
    digest = hashlib.sha256(
        f"{source_id}|{time_index}|{SYNTHETIC_CLOUD_RECIPE}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def synthetic_cloud_alpha(
    *, seed: int, target_fraction: float, size: int = PATCH_SIZE
) -> np.ndarray:
    if not 0.05 <= target_fraction <= 0.95:
        raise ValueError("synthetic cloud target fraction is invalid")
    rng = np.random.default_rng(seed)
    coarse = cv2.resize(
        rng.random((12, 12), dtype=np.float32),
        (size, size),
        interpolation=cv2.INTER_CUBIC,
    )
    medium = cv2.resize(
        rng.random((36, 36), dtype=np.float32),
        (size, size),
        interpolation=cv2.INTER_CUBIC,
    )
    fine = cv2.GaussianBlur(
        rng.random((size, size), dtype=np.float32),
        (0, 0),
        sigmaX=4.0,
        sigmaY=4.0,
    )
    field = 0.58 * coarse + 0.29 * medium + 0.13 * fine
    threshold = float(np.quantile(field, 1.0 - target_fraction))
    binary = (field >= threshold).astype(np.float32)
    feathered = cv2.GaussianBlur(binary, (0, 0), sigmaX=3.2, sigmaY=3.2)
    coverage_cut = float(np.quantile(feathered, 1.0 - target_fraction))
    alpha_cut = 0.25
    maximum_alpha = 0.92
    logit_at_cut = float(np.log(alpha_cut / (maximum_alpha - alpha_cut)))
    logits = (feathered - coverage_cut) / 0.08 + logit_at_cut
    alpha = maximum_alpha / (1.0 + np.exp(-logits))
    return alpha.astype(np.float32)


def apply_synthetic_clouds(
    optical: np.ndarray, alpha: np.ndarray, *, seed: int
) -> np.ndarray:
    if optical.shape != (PATCH_SIZE, PATCH_SIZE, 3) or alpha.shape != (
        PATCH_SIZE,
        PATCH_SIZE,
    ):
        raise ValueError("synthetic-cloud geometry mismatch")
    rng = np.random.default_rng(seed ^ 0x5A17C10D)
    texture = cv2.resize(
        rng.random((24, 24), dtype=np.float32),
        (PATCH_SIZE, PATCH_SIZE),
        interpolation=cv2.INTER_CUBIC,
    )
    texture = cv2.GaussianBlur(texture, (0, 0), sigmaX=2.0)
    cloud_rgb = np.stack(
        (
            226.0 + 24.0 * texture,
            230.0 + 21.0 * texture,
            235.0 + 18.0 * texture,
        ),
        axis=-1,
    )
    opacity = alpha[..., None]
    cloudy = optical.astype(np.float32) * (1.0 - opacity) + cloud_rgb * opacity
    haze = (0.025 + 0.035 * float(alpha.mean())) * (1.0 - opacity)
    cloudy = cloudy * (1.0 - haze) + 220.0 * haze
    return np.rint(np.clip(cloudy, 0.0, 255.0)).astype(np.uint8)


def compose_frame_pair(
    sar: np.ndarray, cloudy_optical: np.ndarray, clear_optical: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    expected = (PATCH_SIZE, PATCH_SIZE, 3)
    if any(frame.shape != expected for frame in (sar, cloudy_optical, clear_optical)):
        raise ValueError("two-panel frame geometry mismatch")
    input_frame = np.concatenate((sar, cloudy_optical), axis=1)
    target_frame = np.concatenate((sar, clear_optical), axis=1)
    return input_frame, target_frame


def encode_rgb(frames: np.ndarray, destination: Path) -> None:
    value = np.asarray(frames)
    if (
        value.ndim != 4
        or value.shape[0] != FRAME_COUNT
        or value.shape[1] != HEIGHT
        or value.shape[-1] != 3
        or value.dtype != np.uint8
    ):
        raise ValueError(f"invalid RGB frame tensor: {value.shape}/{value.dtype}")
    height, width = value.shape[1:3]
    if width not in {INPUT_WIDTH, TARGET_WIDTH}:
        raise ValueError(f"invalid rendered width: {width}")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
        "-map",
        "0:v:0",
        "-an",
        "-map_metadata",
        "-1",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-threads",
        "1",
        "-x264-params",
        "keyint=6:min-keyint=6:scenecut=0",
        "-movflags",
        "+faststart",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-metadata",
        "creation_time=1970-01-01T00:00:00Z",
        str(destination),
    ]
    result = subprocess.run(
        command, input=value.tobytes(), capture_output=True, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))


def decode_rgb(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    width, height = metadata["size"]
    frames = [
        np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
        for payload in reader
    ]
    if not frames:
        raise ValueError(f"video contains no decoded frames: {path}")
    return metadata, np.stack(frames)


def render_pair(
    source: SEN12MSTestSource, selection: Selection
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    input_frames = []
    target_frames = []
    alpha_frames = []
    geometry = []
    seeds = []
    observed_coverages = []
    for frame_index, observation in enumerate(selection.observations):
        s1, s1_profile = source.read_s1(observation.s1)
        s2, s2_profile = source.read_s2(observation.s2)
        frame_geometry = registration_geometry(s1_profile, s2_profile)
        clear = sentinel2_true_color(s2)
        sar = sentinel1_false_color(s1)
        seed = cloud_seed(selection.candidate.source_id, observation.time_index)
        alpha = synthetic_cloud_alpha(
            seed=seed,
            target_fraction=SYNTHETIC_CLOUD_TARGET_FRACTIONS[frame_index],
        )
        cloudy = apply_synthetic_clouds(clear, alpha, seed=seed)
        input_frame, target_frame = compose_frame_pair(sar, cloudy, clear)
        input_frames.append(input_frame)
        target_frames.append(target_frame)
        alpha_frames.append(alpha)
        seeds.append(seed)
        observed_coverages.append(float(np.mean(alpha >= 0.25)))
        geometry.append(frame_geometry)
    inputs = np.ascontiguousarray(np.stack(input_frames), dtype=np.uint8)
    targets = np.ascontiguousarray(np.stack(target_frames), dtype=np.uint8)
    alphas = np.ascontiguousarray(np.stack(alpha_frames), dtype=np.float32)
    return (
        inputs,
        targets,
        {
            "synthetic_cloud_seeds": seeds,
            "synthetic_cloud_target_fractions": list(SYNTHETIC_CLOUD_TARGET_FRACTIONS),
            "synthetic_cloud_observed_fractions": [
                round(item, 6) for item in observed_coverages
            ],
            "input_reference_sha256": hashlib.sha256(inputs.tobytes()).hexdigest(),
            "target_reference_sha256": hashlib.sha256(targets.tobytes()).hexdigest(),
            "alpha_reference_sha256": hashlib.sha256(alphas.tobytes()).hexdigest(),
            "raster_geometry": geometry,
        },
    )
