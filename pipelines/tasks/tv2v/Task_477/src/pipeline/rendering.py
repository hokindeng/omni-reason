"""Deterministic ABI C13 and NOAA-footprint-semantics GLM FED rendering."""

from __future__ import annotations

import hashlib
import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .config import (
    ABI_MAX_K,
    ABI_MIN_K,
    DISPLAY_SCALE,
    FED_BIN_UPPER_BOUNDS,
    FED_PALETTE,
    FPS,
    INVALID_RGB,
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
    TILES,
)

LUT_PATH = Path(__file__).resolve().parents[2] / "assets/G16_corner_lut_fixedgrid.npz"
LUT_SHA256 = "f5b3623706a6811def65d4248573c02909566e34826525952b0d9862ea8590ce"
DISCRETIZATION_RADIANS = 28e-6
LIGHTNING_ELLIPSOID_REV = 1
MAX_CORNER_OFFSET_RADIANS = 0.0002


def scalar_attr(obj: h5py.Dataset | h5py.File, name: str) -> Any:
    value = obj.attrs[name]
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return value


def unsigned_array(dataset: h5py.Dataset) -> np.ndarray:
    array = dataset[()]
    marker = dataset.attrs.get("_Unsigned")
    if isinstance(marker, np.ndarray):
        marker = marker.reshape(-1)[0]
    if isinstance(marker, bytes):
        marker = marker.decode("ascii")
    if str(marker).lower() == "true" and np.issubdtype(array.dtype, np.signedinteger):
        array = array.view(np.dtype(f"u{array.dtype.itemsize}"))
    return array


def unpack(dataset: h5py.Dataset) -> np.ndarray:
    array = unsigned_array(dataset).astype(np.float64)
    scale = float(scalar_attr(dataset, "scale_factor")) if "scale_factor" in dataset.attrs else 1.0
    offset = float(scalar_attr(dataset, "add_offset")) if "add_offset" in dataset.attrs else 0.0
    return array * scale + offset


def tile_for_ordinal(ordinal: int) -> dict[str, int | str]:
    tile = dict(TILES[ordinal % len(TILES)])
    tile["row_end"] = int(tile["row_start"]) + LOGICAL_HEIGHT
    tile["col_end"] = int(tile["col_start"]) + LOGICAL_WIDTH
    return tile


def _validate_abi(handle: h5py.File) -> None:
    for key, value in {"title": "ABI L1b Radiances", "platform_ID": "G16", "scene_id": "CONUS"}.items():
        if scalar_attr(handle, key) != value:
            raise ValueError(f"ABI {key} mismatch")
    if int(unsigned_array(handle["band_id"]).reshape(-1)[0]) != 13:
        raise ValueError("ABI source is not Band 13")
    if scalar_attr(handle["goes_imager_projection"], "sweep_angle_axis") != "x":
        raise ValueError("unexpected ABI sweep-angle convention")


def abi_frame(path: Path, ordinal: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    tile = tile_for_ordinal(ordinal)
    row0, row1 = int(tile["row_start"]), int(tile["row_end"])
    col0, col1 = int(tile["col_start"]), int(tile["col_end"])
    with h5py.File(path, "r") as handle:
        _validate_abi(handle)
        raw_rad = unsigned_array(handle["Rad"])
        radiance = unpack(handle["Rad"])
        dqf = unsigned_array(handle["DQF"])
        fill_value = np.asarray(handle["Rad"].attrs.get("_FillValue")).reshape(-1)[0]
        fill = raw_rad.dtype.type(fill_value)
        good = (dqf == 0) & (raw_rad != fill) & np.isfinite(radiance) & (radiance > 0)
        fk1, fk2 = float(handle["planck_fk1"][()]), float(handle["planck_fk2"][()])
        bc1, bc2 = float(handle["planck_bc1"][()]), float(handle["planck_bc2"][()])
        bt = np.full(radiance.shape, np.nan, dtype=np.float32)
        bt[good] = ((fk2 / np.log(fk1 / radiance[good] + 1.0)) - bc1) / bc2
        if bt.shape != (1500, 2500):
            raise ValueError(f"unexpected ABI shape {bt.shape}")
        cropped = bt[row0:row1, col0:col1]
        earth = np.isfinite(cropped)
        if int(earth.sum()) < int(0.70 * LOGICAL_HEIGHT * LOGICAL_WIDTH):
            raise ValueError("ABI tile has less than 70% valid native-grid cells")
        gray = np.clip(
            (ABI_MAX_K - np.nan_to_num(cropped, nan=ABI_MAX_K))
            / (ABI_MAX_K - ABI_MIN_K)
            * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        rgb[~earth] = INVALID_RGB
        x, y = unpack(handle["x"]), unpack(handle["y"])
        projection = handle["goes_imager_projection"]
        grid = {
            "x": x,
            "y": y,
            "dx": float(x[1] - x[0]),
            "dy": abs(float(y[1] - y[0])),
            "longitude_of_projection_origin": float(scalar_attr(projection, "longitude_of_projection_origin")),
            "tile": tile,
        }
        facts = {
            "time_coverage_start": scalar_attr(handle, "time_coverage_start"),
            "time_coverage_end": scalar_attr(handle, "time_coverage_end"),
            "good_source_pixels": int(good.sum()),
            "valid_output_cells": int(earth.sum()),
            "brightness_temperature_min_k": round(float(np.nanmin(cropped)), 4),
            "brightness_temperature_max_k": round(float(np.nanmax(cropped)), 4),
            "tile_name": tile["name"],
        }
    rgb = np.repeat(np.repeat(rgb, DISPLAY_SCALE, axis=0), DISPLAY_SCALE, axis=1)
    return rgb, earth, {"grid": grid, "facts": facts}


@lru_cache(maxsize=1)
def _corner_interpolators() -> tuple[list[Any], list[Any]]:
    if hashlib.sha256(LUT_PATH.read_bytes()).hexdigest() != LUT_SHA256:
        raise ValueError("GLM detector-corner LUT SHA-256 mismatch")
    with np.load(LUT_PATH) as data:
        x_lut = data["x"] * 1e-6
        y_lut = data["y"] * 1e-6
        corners = data["corners"] * 1e-6
    if float(np.max(np.abs(corners))) >= MAX_CORNER_OFFSET_RADIANS:
        raise ValueError("configured GLM footprint prefilter margin is too small")
    points = (x_lut.ravel(), y_lut.ravel())
    linear, nearest = [], []
    for corner in range(4):
        for coordinate in range(2):
            values = corners[:, :, corner, coordinate].ravel()
            linear.append(LinearNDInterpolator(points, values))
            nearest.append(NearestNDInterpolator(points, values))
    return linear, nearest


def _event_quads(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    linear, nearest = _corner_interpolators()
    points = np.column_stack((x, y))
    quads = np.empty((len(x), 4, 2), dtype=np.float64)
    extrapolated = np.zeros(len(x), dtype=bool)
    for corner in range(4):
        for coordinate in range(2):
            index = corner * 2 + coordinate
            offset = linear[index](points)
            missing = ~np.isfinite(offset)
            if np.any(missing):
                extrapolated |= missing
                offset[missing] = nearest[index](points[missing])
            quads[:, corner, coordinate] = (x if coordinate == 0 else y) + offset
    return quads, extrapolated


def _lightning_fixed_grid(lon: np.ndarray, lat: np.ndarray, satellite_lon: float) -> tuple[np.ndarray, np.ndarray]:
    # glmtools/Bruning revision-1 navigation: undo LCFA lightning-ellipsoid
    # geolocation and recover GOES-R ABI fixed-grid detector coordinates.
    re_ltg, rp_ltg = 6_392_137.0, 6_362_755.0
    re, rp, perspective_height = 6_378_137.0, 6_356_752.31414, 35_786_023.0
    flatten_ltg, flatten = (re_ltg - rp_ltg) / re_ltg, (re - rp) / re
    satellite_height = perspective_height + re
    delta_lon = np.asarray(lon, dtype=np.float64) - satellite_lon
    delta_lon[delta_lon < -180.0] += 360.0
    delta_lon[delta_lon > 180.0] -= 360.0
    lon_rad, lat_rad = np.radians(delta_lon), np.radians(lat)
    geocentric_lat = np.arctan((1.0 - flatten) ** 2.0 * np.tan(lat_rad))
    cos_lat, sin_lat = np.cos(geocentric_lat), np.sin(geocentric_lat)
    radius = re_ltg * (1.0 - flatten_ltg) / np.sqrt(
        1.0 - flatten_ltg * (2.0 - flatten_ltg) * cos_lat * cos_lat
    )
    vx = radius * cos_lat * np.cos(lon_rad) - satellite_height
    vy = radius * cos_lat * np.sin(lon_rad)
    vz = radius * sin_lat
    magnitude = np.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / -magnitude, vy / -magnitude, vz / magnitude
    return -np.arcsin(vy), np.arctan(vz / vx)


def _clip_axis(poly: list[np.ndarray], axis: int, boundary: float, keep_greater: bool) -> list[np.ndarray]:
    output: list[np.ndarray] = []
    if not poly:
        return output
    previous = poly[-1]
    previous_inside = previous[axis] >= boundary if keep_greater else previous[axis] <= boundary
    for current in poly:
        current_inside = current[axis] >= boundary if keep_greater else current[axis] <= boundary
        if current_inside != previous_inside:
            fraction = (boundary - previous[axis]) / (current[axis] - previous[axis])
            output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current)
        previous, previous_inside = current, current_inside
    return output


def polygon_rectangle_area(poly: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> float:
    clipped = [np.asarray(point, dtype=np.float64) for point in poly]
    for axis, boundary, keep_greater in ((0, xmin, True), (0, xmax, False), (1, ymin, True), (1, ymax, False)):
        clipped = _clip_axis(clipped, axis, boundary, keep_greater)
        if len(clipped) < 3:
            return 0.0
    points = np.asarray(clipped)
    return 0.5 * abs(float(np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(points[:, 1], np.roll(points[:, 0], -1))))


def glm_footprint_fed(path: Path, grid: dict[str, Any]) -> tuple[np.ndarray, dict[str, int]]:
    tile = grid["tile"]
    row1, col0 = int(tile["row_end"]), int(tile["col_start"])
    x, y, dx, dy = grid["x"], grid["y"], grid["dx"], grid["dy"]
    x_edges = x[col0] - dx / 2.0 + np.arange(LOGICAL_WIDTH + 1) * dx
    y_edges = y[row1 - 1] - dy / 2.0 + np.arange(LOGICAL_HEIGHT + 1) * dy
    fed = np.zeros((LOGICAL_HEIGHT, LOGICAL_WIDTH), dtype=np.float64)
    with h5py.File(path, "r") as handle:
        if scalar_attr(handle, "title") != "GLM L2 Lightning Detections: Events, Groups, and Flashes":
            raise ValueError("unexpected GLM title")
        if scalar_attr(handle, "platform_ID") != "G16":
            raise ValueError("unexpected GLM platform")
        navigated = float(handle["percent_navigated_L1b_events"][()])
        uncorrectable = float(handle["percent_uncorrectable_L0_errors"][()])
        if navigated < 0.95 or uncorrectable > 0.0:
            raise ValueError("GLM product fails frozen navigation/L0 quality thresholds")
        if float(handle["lon_field_of_view"][()]) != grid["longitude_of_projection_origin"]:
            raise ValueError("GLM and ABI projection origins differ")
        event_group = unsigned_array(handle["event_parent_group_id"]).astype(np.uint64)
        event_lat, event_lon = unpack(handle["event_lat"]), unpack(handle["event_lon"])
        group_id = unsigned_array(handle["group_id"]).astype(np.uint64)
        group_flash = unsigned_array(handle["group_parent_flash_id"]).astype(np.uint64)
        group_qf = unsigned_array(handle["group_quality_flag"])
        flash_id = unsigned_array(handle["flash_id"]).astype(np.uint64)
        flash_qf = unsigned_array(handle["flash_quality_flag"])
        good_flashes = {int(value) for value in flash_id[flash_qf == 0]}
        group_map = {
            int(group): int(flash)
            for group, flash, quality in zip(group_id, group_flash, group_qf, strict=True)
            if int(quality) == 0 and int(flash) in good_flashes
        }
        parents = np.fromiter(
            (group_map.get(int(group), -1) for group in event_group),
            dtype=np.int64,
            count=len(event_group),
        )
        linked = (parents >= 0) & np.isfinite(event_lat) & np.isfinite(event_lon)
        if not np.any(linked):
            return fed, {"events": len(event_group), "quality_linked_events": 0, "event_pixels_total": 0, "event_pixels_in_tile_margin": 0, "interpolator_extrapolations": 0, "polygon_cell_intersections": 0}
        event_x, event_y = _lightning_fixed_grid(
            event_lon[linked], event_lat[linked], float(handle["lon_field_of_view"][()])
        )
        linked_parents = parents[linked]
    x_index = ((event_x + 0.31) / DISCRETIZATION_RADIANS).astype(np.uint64)
    y_index = ((event_y + 0.31) / DISCRETIZATION_RADIANS).astype(np.uint64)
    x_span = np.asarray(0.62 / DISCRETIZATION_RADIANS, dtype=np.uint64)
    pixel_ids, inverse = np.unique(x_index + y_index * x_span, return_inverse=True)
    population = np.bincount(inverse)
    center_x = np.bincount(inverse, weights=event_x) / population
    center_y = np.bincount(inverse, weights=event_y) / population
    pixel_flash_pairs = np.unique(
        np.column_stack((inverse, linked_parents)), axis=0
    )
    flash_counts = np.bincount(
        pixel_flash_pairs[:, 0], minlength=len(pixel_ids)
    ).astype(np.float64)
    local = (
        (center_x >= x_edges[0] - MAX_CORNER_OFFSET_RADIANS)
        & (center_x <= x_edges[-1] + MAX_CORNER_OFFSET_RADIANS)
        & (center_y >= y_edges[0] - MAX_CORNER_OFFSET_RADIANS)
        & (center_y <= y_edges[-1] + MAX_CORNER_OFFSET_RADIANS)
    )
    local_count = int(local.sum())
    center_x, center_y, flash_counts = center_x[local], center_y[local], flash_counts[local]
    quads, extrapolated = _event_quads(center_x, center_y)
    cell_area = dx * dy
    intersections = 0
    for poly, flash_count in zip(quads, flash_counts, strict=True):
        minimum, maximum = poly.min(axis=0), poly.max(axis=0)
        if maximum[0] <= x_edges[0] or minimum[0] >= x_edges[-1] or maximum[1] <= y_edges[0] or minimum[1] >= y_edges[-1]:
            continue
        left = max(0, math.floor((minimum[0] - x_edges[0]) / dx))
        right = min(LOGICAL_WIDTH - 1, math.floor((maximum[0] - x_edges[0]) / dx))
        bottom = max(0, math.floor((minimum[1] - y_edges[0]) / dy))
        top = min(LOGICAL_HEIGHT - 1, math.floor((maximum[1] - y_edges[0]) / dy))
        for bottom_row in range(bottom, top + 1):
            row = LOGICAL_HEIGHT - 1 - bottom_row
            for column in range(left, right + 1):
                area = polygon_rectangle_area(
                    poly, x_edges[column], x_edges[column + 1], y_edges[bottom_row], y_edges[bottom_row + 1]
                )
                if area > 0.0:
                    fed[row, column] += flash_count * area / cell_area
                    intersections += 1
    return fed, {
        "events": len(event_group),
        "quality_linked_events": int(linked.sum()),
        "event_pixels_total": len(pixel_ids),
        "event_pixels_in_tile_margin": local_count,
        "interpolator_extrapolations": int(extrapolated.sum()),
        "polygon_cell_intersections": intersections,
    }


def fed_frame(glm_paths: list[Path], grid: dict[str, Any], earth: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if len(glm_paths) != 15:
        raise ValueError("each target frame requires exactly fifteen GLM products")
    fed = np.zeros((LOGICAL_HEIGHT, LOGICAL_WIDTH), dtype=np.float64)
    totals = {"events": 0, "quality_linked_events": 0, "event_pixels_total": 0, "event_pixels_in_tile_margin": 0, "interpolator_extrapolations": 0, "polygon_cell_intersections": 0}
    for path in glm_paths:
        partial, facts = glm_footprint_fed(path, grid)
        fed += partial
        for key in totals:
            totals[key] += facts[key]
    fed = np.rint(fed * 16.0) / 16.0
    classes = np.digitize(fed, FED_BIN_UPPER_BOUNDS, right=True)
    rgb = FED_PALETTE[classes]
    rgb[~earth] = INVALID_RGB
    rgb = np.repeat(np.repeat(rgb, DISPLAY_SCALE, axis=0), DISPLAY_SCALE, axis=1)
    totals.update(
        {
            "fed_sum": round(float(fed[earth].sum()), 4),
            "nonzero_cells": int(np.count_nonzero(fed[earth])),
            "max_fed": round(float(fed[earth].max()), 4),
            "highest_palette_class_cells": int(np.count_nonzero(classes[earth] == len(FED_PALETTE) - 1)),
            "quantization": "nearest 1/16 flash per cell",
        }
    )
    return rgb, fed, totals


def encode_h264(path: Path, frames: np.ndarray) -> None:
    height, width = frames.shape[1:3]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
        "-an", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    result = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
