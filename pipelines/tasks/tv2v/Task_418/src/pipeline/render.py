"""Calibrate native ABI values, enforce pair quality, and encode deterministic MP4s."""

from __future__ import annotations

import json
import math
import subprocess
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pyproj import CRS, Transformer

from .config import (
    BT_MAX_K,
    BT_MIN_K,
    C02_NATIVE_SCALE,
    FRAME_COUNT,
    MAX_ROW_TIME_DELTA_SECONDS,
    MAX_SOLAR_ZENITH_DEGREES,
    MIN_GOOD_FRACTION,
    MIN_TARGET_MEAN_ABS_DELTA_K,
    OUTPUT_FPS,
    OUTPUT_SIZE,
    VISIBLE_CLIP_MAX,
    VISIBLE_GAMMA,
)
from .source import read_npy


def _calibrate(packed: np.ndarray, calibration: dict[str, Any]) -> np.ndarray:
    unsigned = packed.astype(np.uint16).astype(np.float32)
    return unsigned * float(calibration["rad_scale_factor"]) + float(calibration["rad_add_offset"])


def _visible_frame(rad: np.ndarray, dqf: np.ndarray, calibration: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    valid = (dqf.astype(np.uint8) == 0) & (rad.astype(np.uint16) != int(calibration["rad_fill_value"]))
    good_fraction = float(valid.mean())
    values = _calibrate(rad, calibration) * float(calibration["kappa0"])
    h = OUTPUT_SIZE
    values = values.reshape(h, C02_NATIVE_SCALE, h, C02_NATIVE_SCALE)
    valid_blocks = valid.reshape(h, C02_NATIVE_SCALE, h, C02_NATIVE_SCALE)
    count = valid_blocks.sum(axis=(1, 3))
    summed = np.where(valid_blocks, values, 0.0).sum(axis=(1, 3))
    reflectance = np.divide(summed, count, out=np.zeros_like(summed), where=count > 0)
    image = np.power(np.clip(reflectance / VISIBLE_CLIP_MAX, 0.0, 1.0), 1.0 / VISIBLE_GAMMA)
    return np.rint(image * 255.0).astype(np.uint8), reflectance.astype(np.float32), good_fraction


def _infrared_frame(rad: np.ndarray, dqf: np.ndarray, calibration: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    valid = (dqf.astype(np.uint8) == 0) & (rad.astype(np.uint16) != int(calibration["rad_fill_value"]))
    radiance = _calibrate(rad, calibration)
    valid &= radiance > 0
    good_fraction = float(valid.mean())
    fk1, fk2 = float(calibration["planck_fk1"]), float(calibration["planck_fk2"])
    bc1, bc2 = float(calibration["planck_bc1"]), float(calibration["planck_bc2"])
    safe = np.where(valid, radiance, np.nan)
    temperature = (fk2 / np.log(fk1 / safe + 1.0) - bc1) / bc2
    normalized = (BT_MAX_K - np.nan_to_num(temperature, nan=BT_MAX_K)) / (BT_MAX_K - BT_MIN_K)
    return np.rint(np.clip(normalized, 0.0, 1.0) * 255.0).astype(np.uint8), temperature.astype(np.float32), good_fraction


def _pixel_times(row_bounds: np.ndarray, width: int) -> np.ndarray:
    fractions = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    return row_bounds[:, :1] + fractions * (row_bounds[:, 1:2] - row_bounds[:, :1])


def _solar_zenith(latitude: np.ndarray, longitude: np.ndarray, unix_seconds: np.ndarray) -> np.ndarray:
    # Vectorized NOAA fractional-year solar-position approximation.
    first = datetime.fromtimestamp(float(unix_seconds.flat[0]), tz=timezone.utc)
    day = first.timetuple().tm_yday
    minutes = (unix_seconds % 86400.0) / 60.0
    hour = minutes / 60.0
    gamma = 2.0 * math.pi / 365.0 * (day - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    true_solar_minutes = (minutes + eqtime + 4.0 * longitude) % 1440.0
    hour_angle = np.deg2rad(true_solar_minutes / 4.0 - 180.0)
    lat = np.deg2rad(latitude)
    cosine = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle)
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _lat_lon_grid(x_radians: np.ndarray, y_radians: np.ndarray, projection: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    height = float(projection["perspective_point_height"])
    geos = CRS.from_proj4(
        f"+proj=geos +h={height} +lon_0={float(projection['longitude_of_projection_origin'])} "
        f"+sweep=x +a={float(projection['semi_major_axis'])} +b={float(projection['semi_minor_axis'])} "
        "+units=m +no_defs"
    )
    transformer = Transformer.from_crs(geos, "EPSG:4326", always_xy=True)
    x_grid, y_grid = np.meshgrid(x_radians * height, y_radians * height)
    longitude, latitude = transformer.transform(x_grid, y_grid)
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("tile contains off-Earth projection coordinates")
    return latitude, longitude


def encode_gray_video(frames: Iterable[np.ndarray], destination: Path) -> None:
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "gray",
        "-s:v", f"{OUTPUT_SIZE}x{OUTPUT_SIZE}", "-r", str(OUTPUT_FPS), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0",
        "-threads", "1", "-map_metadata", "-1", "-movflags", "+faststart", "-y", str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            if frame.shape != (OUTPUT_SIZE, OUTPUT_SIZE) or frame.dtype != np.uint8:
                raise ValueError("renderer emitted a non-canonical frame")
            process.stdin.write(frame.tobytes(order="C"))
        process.stdin.close()
        code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if code != 0:
        raise RuntimeError(f"ffmpeg exited {code}")


def render_archive(archive: Path, *, input_path: Path, target_path: Path) -> dict[str, Any]:
    visible_images: list[np.ndarray] = []
    infrared_images: list[np.ndarray] = []
    reflectance_frames: list[np.ndarray] = []
    temperature_frames: list[np.ndarray] = []
    input_good: list[float] = []
    target_good: list[float] = []
    row_time_deltas: list[float] = []
    max_sza: list[float] = []
    with zipfile.ZipFile(archive) as zipped:
        manifest = json.loads(zipped.read("manifest.json"))
        x13, y13 = read_npy(zipped, "grid/C13_x.npy"), read_npy(zipped, "grid/C13_y.npy")
        projection = manifest["frames"][0]["channels"]["C13"]["projection"]
        latitude, longitude = _lat_lon_grid(x13, y13, projection)
        for index, frame in enumerate(manifest["frames"]):
            c02 = frame["channels"]["C02"]
            c13 = frame["channels"]["C13"]
            rad02 = read_npy(zipped, f"frames/{index:03d}/C02_rad.npy")
            dqf02 = read_npy(zipped, f"frames/{index:03d}/C02_dqf.npy")
            rad13 = read_npy(zipped, f"frames/{index:03d}/C13_rad.npy")
            dqf13 = read_npy(zipped, f"frames/{index:03d}/C13_dqf.npy")
            image02, reflectance, good02 = _visible_frame(rad02, dqf02, c02["calibration"])
            image13, temperature, good13 = _infrared_frame(rad13, dqf13, c13["calibration"])
            if min(good02, good13) < MIN_GOOD_FRACTION:
                raise ValueError(f"frame {index} good-pixel fraction below threshold")
            rows02 = read_npy(zipped, f"frames/{index:03d}/C02_row_times.npy").reshape(OUTPUT_SIZE, C02_NATIVE_SCALE, 2).mean(axis=1)
            rows13 = read_npy(zipped, f"frames/{index:03d}/C13_row_times.npy")
            delta = float(np.max(np.abs(rows02 - rows13)))
            if delta > MAX_ROW_TIME_DELTA_SECONDS:
                raise ValueError(f"frame {index} row-time delta {delta:.3f}s exceeds limit")
            unix_offset = 946_728_000.0
            pixel_seconds = _pixel_times(rows13, OUTPUT_SIZE) + unix_offset
            sza = float(np.max(_solar_zenith(latitude, longitude, pixel_seconds)))
            if sza > MAX_SOLAR_ZENITH_DEGREES:
                raise ValueError(f"frame {index} maximum solar zenith {sza:.2f} exceeds limit")
            visible_images.append(image02)
            infrared_images.append(image13)
            reflectance_frames.append(reflectance)
            temperature_frames.append(temperature)
            input_good.append(good02)
            target_good.append(good13)
            row_time_deltas.append(delta)
            max_sza.append(sza)
    target_motion = float(np.nanmean([
        np.nanmean(np.abs(b - a)) for a, b in zip(temperature_frames, temperature_frames[1:])
    ]))
    if target_motion < MIN_TARGET_MEAN_ABS_DELTA_K:
        raise ValueError(f"target motion {target_motion:.5f} K below threshold")
    input_motion = float(np.nanmean([
        np.nanmean(np.abs(b - a)) for a, b in zip(reflectance_frames, reflectance_frames[1:])
    ]))
    encode_gray_video(visible_images, input_path)
    encode_gray_video(infrared_images, target_path)
    return {
        "minimum_input_good_fraction": min(input_good),
        "minimum_target_good_fraction": min(target_good),
        "maximum_row_time_delta_seconds": max(row_time_deltas),
        "maximum_solar_zenith_degrees": max(max_sza),
        "input_mean_abs_consecutive_delta_reflectance": input_motion,
        "target_mean_abs_consecutive_delta_kelvin": target_motion,
    }
