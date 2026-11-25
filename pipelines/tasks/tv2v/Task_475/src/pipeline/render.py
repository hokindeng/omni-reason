"""Deterministic camera and Navtech return-power rendering."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import (
    CART_RESOLUTION_M,
    CLIP_LENGTH,
    FPS,
    FRONT_FOV_RENDERER_CONTRACT_DIGEST,
    INPUT_HEIGHT,
    INPUT_VIDEO_CRF,
    INPUT_WIDTH,
    RADAR_ENCODER_SIZE,
    RADAR_MIN_RANGE_M,
    RADAR_RANGE_OFFSET_M,
    RADAR_UPGRADE_TIME_S,
    TARGET_HEIGHT,
    TARGET_VIDEO_CRF,
    TARGET_WIDTH,
)


def load_matrix(path: Path, shape: tuple[int, int]) -> np.ndarray:
    matrix = np.loadtxt(path)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"invalid calibration matrix: {path}")
    return matrix


def camera_forward_yaw(cache_root: Path, sequence: str) -> float:
    calibration_root = cache_root / sequence / "calib"
    projection = load_matrix(calibration_root / "P_camera.txt", (4, 4))
    if not np.allclose(projection[3], np.array([0.0, 0.0, 0.0, 1.0])):
        raise ValueError(
            f"invalid homogeneous camera projection row: {sequence}"
        )
    t_camera_lidar = load_matrix(
        calibration_root / "T_camera_lidar.txt", (4, 4)
    )
    t_radar_lidar = load_matrix(
        calibration_root / "T_radar_lidar.txt", (4, 4)
    )
    t_radar_camera = t_radar_lidar @ np.linalg.inv(t_camera_lidar)
    direction = t_radar_camera[:3, :3] @ np.array([0.0, 0.0, 1.0])
    horizontal_norm = float(np.hypot(direction[0], direction[1]))
    if horizontal_norm < 0.99:
        raise ValueError(
            f"camera forward is not sufficiently horizontal: {sequence}: "
            f"{horizontal_norm}"
        )
    return float(math.atan2(direction[1], direction[0]))


def camera_horizontal_fov(cache_root: Path, sequence: str) -> dict[str, float | int]:
    projection = load_matrix(
        cache_root / sequence / "calib" / "P_camera.txt", (4, 4)
    )
    if not np.allclose(projection[3], np.array([0.0, 0.0, 0.0, 1.0])):
        raise ValueError(f"invalid homogeneous camera projection row: {sequence}")
    fx = float(projection[0, 0])
    cx = float(projection[0, 2])
    if fx <= 0 or not 0.0 <= cx <= 2447.0:
        raise ValueError(f"invalid front-camera intrinsics: {sequence}")
    left_slope = (0.0 - cx) / fx
    right_slope = (2447.0 - cx) / fx
    return {
        "source_image_width_px": 2448,
        "fx_px": fx,
        "cx_px": cx,
        "left_slope_right_over_forward": left_slope,
        "right_slope_right_over_forward": right_slope,
        "left_angle_deg": math.degrees(math.atan(left_slope)),
        "right_angle_deg": math.degrees(math.atan(right_slope)),
        "total_horizontal_fov_deg": math.degrees(
            math.atan(right_slope) - math.atan(left_slope)
        ),
    }


def target_pixel_center_extents() -> dict[str, list[float]]:
    """Derive the declared metric extents from the renderer's pixel-center grid."""

    lateral_min = (0.5 - TARGET_WIDTH / 2.0) * CART_RESOLUTION_M
    lateral_max = (TARGET_WIDTH - 0.5 - TARGET_WIDTH / 2.0) * CART_RESOLUTION_M
    forward_min = 0.5 * CART_RESOLUTION_M
    forward_max = (TARGET_HEIGHT - 0.5) * CART_RESOLUTION_M
    return {
        "lateral_pixel_center_extent_m": [
            round(lateral_min, 4),
            round(lateral_max, 4),
        ],
        "forward_pixel_center_extent_m": [
            round(forward_min, 4),
            round(forward_max, 4),
        ],
    }


def front_fov_contract(
    horizontal_fov: dict[str, float | int],
) -> dict[str, Any]:
    contract: dict[str, Any] = {
        "source": "official Boreas polar radar uint8 power/FFT-intensity PNG",
        "view": (
            "top-down forward Cartesian sector; vehicle at bottom center; "
            "camera-forward up; camera-right right"
        ),
        "horizontal_fov_rule": (
            "retain a target pixel iff its right/forward slope is between rays "
            "through source camera pixel centers u=0 and u=2447, derived from "
            "P_camera fx,cx"
        ),
        "vertical_fov_applied": False,
        "outside_horizontal_fov_value_uint8": 0,
        "target_width_px": TARGET_WIDTH,
        "target_height_px": TARGET_HEIGHT,
        "cart_resolution_m_per_pixel": CART_RESOLUTION_M,
        **target_pixel_center_extents(),
        "interpolation": (
            "bilinear with azimuth crossover and measured-azimuth wobble correction"
        ),
        "intensity": (
            "linear source uint8; bilinear interpolation; floor to uint8; "
            "no per-frame normalization"
        ),
        "radar_range_offset_m": RADAR_RANGE_OFFSET_M,
        "near_range_suppression_m": RADAR_MIN_RANGE_M,
        "camera_horizontal_fov": horizontal_fov,
    }
    canonical = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    observed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if observed != FRONT_FOV_RENDERER_CONTRACT_DIGEST:
        raise ValueError(
            f"front-FOV render contract drift: {observed} != "
            f"{FRONT_FOV_RENDERER_CONTRACT_DIGEST}"
        )
    return {**contract, "contract_sha256": observed}


def radar_resolution(timestamp_us: int) -> float:
    if timestamp_us / 1_000_000 > RADAR_UPGRADE_TIME_S:
        return 0.04381
    return 0.0596


def render_radar(
    path: Path,
    timestamp_us: int,
    yaw: float,
    horizontal_fov: dict[str, float | int],
) -> tuple[np.ndarray, dict[str, Any]]:
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.ndim != 2 or raw.shape[1] <= 11:
        raise ValueError(f"invalid Boreas radar PNG: {path}")
    azimuth_timestamps = raw[:, :8].copy().view("<i8").reshape(-1)
    midpoint = int(azimuth_timestamps[len(azimuth_timestamps) // 2 - 1])
    if midpoint != timestamp_us:
        raise ValueError(
            f"radar scan midpoint does not match filename timestamp: {path}"
        )
    azimuths = (
        raw[:, 8:10].copy().view("<u2").reshape(-1).astype(np.float32)
        / RADAR_ENCODER_SIZE
        * 2.0
        * np.pi
    )
    if np.any(np.diff(azimuths) <= 0):
        raise ValueError(f"radar azimuths are not strictly increasing: {path}")

    resolution = radar_resolution(timestamp_us)
    power = raw[:, 11:].astype(np.float32) / 255.0
    power[:, : round(RADAR_MIN_RANGE_M / resolution)] = 0.0

    camera_right_axis = (
        np.arange(TARGET_WIDTH, dtype=np.float32) + 0.5 - TARGET_WIDTH / 2.0
    ) * CART_RESOLUTION_M
    camera_forward_axis = (
        TARGET_HEIGHT - np.arange(TARGET_HEIGHT, dtype=np.float32) - 0.5
    ) * CART_RESOLUTION_M
    camera_right, camera_forward = np.meshgrid(
        camera_right_axis, camera_forward_axis
    )
    horizontal_ratio = camera_right / camera_forward
    fov_mask = (
        horizontal_ratio
        >= float(horizontal_fov["left_slope_right_over_forward"])
    ) & (
        horizontal_ratio
        <= float(horizontal_fov["right_slope_right_over_forward"])
    )
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    radar_x = camera_forward * cos_yaw - camera_right * sin_yaw
    radar_y = camera_forward * sin_yaw + camera_right * cos_yaw
    sample_range = np.hypot(radar_x, radar_y)
    sample_angle = np.arctan2(radar_y, radar_x)
    sample_angle += (sample_angle < 0).astype(np.float32) * 2.0 * np.pi

    sample_u = (sample_range - resolution / 2.0 - RADAR_RANGE_OFFSET_M) / resolution
    sample_u[sample_u < 0] = 0
    azimuth_count = azimuths.shape[0]
    upper = np.searchsorted(azimuths, sample_angle)
    upper[upper == azimuth_count] -= 1
    lower = upper - 1
    lower[lower < 0] += 1
    upper_angle = azimuths[upper]
    difference = sample_angle - upper_angle
    lower_angle = azimuths[lower]
    fraction = (
        difference
        * (difference < 0)
        * (upper > 0)
        / (upper_angle - lower_angle + 1e-14)
    )
    sample_v = (upper + fraction).astype(np.float32) + 1.0
    wrapped = np.concatenate((power[-1:], power, power[:1]), axis=0)
    cartesian = cv2.remap(
        wrapped,
        np.stack((sample_u, sample_v), axis=-1),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rendered = np.clip(cartesian * 255.0, 0, 255).astype(np.uint8)
    rendered[~fov_mask] = 0
    statistics = {
        "radar_resolution_m_per_bin": resolution,
        "azimuth_count": int(raw.shape[0]),
        "range_bin_count": int(raw.shape[1] - 11),
        "valid_azimuth_count": int(np.count_nonzero(raw[:, 10] == 255)),
        "minimum": int(rendered.min()),
        "maximum": int(rendered.max()),
        "mean": round(float(rendered.mean()), 6),
        "standard_deviation": round(float(rendered.std()), 6),
        "nonzero_fraction": round(
            float(np.count_nonzero(rendered) / rendered.size), 8
        ),
        "fov_mask_fraction": round(
            float(np.count_nonzero(fov_mask) / fov_mask.size), 8
        ),
        "nonzero_outside_fov": int(np.count_nonzero(rendered[~fov_mask])),
    }
    return rendered, statistics


def render_camera(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (2048, 2448):
        raise ValueError(
            f"unexpected official front-camera image dimensions: {path}: "
            f"{None if image is None else image.shape}"
        )
    return cv2.resize(
        image,
        (INPUT_WIDTH, INPUT_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )


def encode_video(
    frames: list[np.ndarray],
    output: Path,
    work_root: Path,
    *,
    crf: int,
) -> None:
    if len(frames) != CLIP_LENGTH:
        raise ValueError(f"Task_475 videos require exactly {CLIP_LENGTH} frames")
    if crf not in {INPUT_VIDEO_CRF, TARGET_VIDEO_CRF}:
        raise ValueError(f"unsupported Task_475 video CRF: {crf}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required")
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task475-frames-", dir=work_root) as temp:
        frame_root = Path(temp)
        for index, frame in enumerate(frames):
            if not cv2.imwrite(str(frame_root / f"frame_{index:03d}.png"), frame):
                raise RuntimeError("could not write temporary PNG frame")
        temporary = output.with_name(output.stem + ".tmp.mp4")
        if output.exists() or temporary.exists():
            raise FileExistsError(f"video output collision: {output}")
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                str(frame_root / "frame_%03d.png"),
                "-frames:v",
                str(CLIP_LENGTH),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                str(temporary),
            ],
            check=True,
        )
        temporary.replace(output)


def ffprobe(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe is required")
    completed = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(completed.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    return streams[0]
