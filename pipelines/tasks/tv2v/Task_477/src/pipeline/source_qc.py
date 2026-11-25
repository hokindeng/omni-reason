"""Target-blind structural source QC for Task_477 Full preflight."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .config import LOGICAL_HEIGHT, LOGICAL_WIDTH, TILES
from .rendering import scalar_attr, unpack, unsigned_array
from .selection import parse_goes_start


def validate_internal_time(handle: h5py.File, path: Path) -> tuple[str, str]:
    start_text = str(scalar_attr(handle, "time_coverage_start"))
    end_text = str(scalar_attr(handle, "time_coverage_end"))
    start = datetime.fromisoformat(start_text.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )
    end = datetime.fromisoformat(end_text.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )
    if not timedelta(seconds=0) < end - start < timedelta(minutes=5):
        raise ValueError(f"source internal coverage duration mismatch: {path}")
    if abs((start - parse_goes_start(path.name)).total_seconds()) >= 1.0:
        raise ValueError(f"source key/internal start mismatch: {path}")
    return start_text, end_text


def audit_abi_source(path: Path, tile_indices: set[int]) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        if "-M6C13_G16_" not in path.name:
            raise ValueError(f"ABI filename is not GOES-16 Mode 6 Band 13: {path}")
        expected = {
            "title": "ABI L1b Radiances",
            "platform_ID": "G16",
            "scene_id": "CONUS",
        }
        for key, value in expected.items():
            if scalar_attr(handle, key) != value:
                raise ValueError(f"ABI {key} mismatch: {path}")
        if int(unsigned_array(handle["band_id"]).reshape(-1)[0]) != 13:
            raise ValueError(f"ABI source is not Band 13: {path}")
        projection = handle["goes_imager_projection"]
        if scalar_attr(projection, "sweep_angle_axis") != "x":
            raise ValueError(f"ABI sweep-angle mismatch: {path}")
        if float(scalar_attr(projection, "longitude_of_projection_origin")) != -75.0:
            raise ValueError(f"ABI projection origin mismatch: {path}")
        start_text, end_text = validate_internal_time(handle, path)
        raw = unsigned_array(handle["Rad"])
        radiance = unpack(handle["Rad"])
        dqf = unsigned_array(handle["DQF"])
        if raw.shape != (1500, 2500) or dqf.shape != raw.shape:
            raise ValueError(f"ABI array shape mismatch: {path}")
        fill_value = np.asarray(handle["Rad"].attrs.get("_FillValue")).reshape(-1)[0]
        fill = raw.dtype.type(fill_value)
        valid = (dqf == 0) & (raw != fill) & np.isfinite(radiance) & (radiance > 0)
        fractions: dict[str, float] = {}
        tile_quality: dict[str, str] = {}
        for index in sorted(tile_indices):
            tile = TILES[index]
            row0, col0 = int(tile["row_start"]), int(tile["col_start"])
            fraction = float(
                valid[
                    row0 : row0 + LOGICAL_HEIGHT,
                    col0 : col0 + LOGICAL_WIDTH,
                ].mean()
            )
            fractions[str(index)] = round(fraction, 8)
            tile_quality[str(index)] = "PASS" if fraction >= 0.70 else "EXCLUDE"
        return {
            "product": "ABI-L1b-RadC-M6C13",
            "status": "PASS",
            "tiles_checked": sorted(tile_indices),
            "minimum_valid_fraction": min(fractions.values()),
            "valid_fractions": fractions,
            "tile_quality": tile_quality,
            "minimum_required_valid_fraction": 0.70,
            "time_coverage_start": start_text,
            "time_coverage_end": end_text,
        }


def audit_glm_source(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        if "_G16_" not in path.name:
            raise ValueError(f"GLM filename is not GOES-16: {path}")
        if scalar_attr(handle, "title") != (
            "GLM L2 Lightning Detections: Events, Groups, and Flashes"
        ):
            raise ValueError(f"GLM title mismatch: {path}")
        if scalar_attr(handle, "platform_ID") != "G16":
            raise ValueError(f"GLM platform mismatch: {path}")
        navigated = float(handle["percent_navigated_L1b_events"][()])
        uncorrectable = float(handle["percent_uncorrectable_L0_errors"][()])
        if navigated < 0.95 or uncorrectable > 0.0:
            raise ValueError(f"GLM navigation/L0 quality threshold failed: {path}")
        if float(handle["lon_field_of_view"][()]) != -75.0:
            raise ValueError(f"GLM projection origin mismatch: {path}")
        start_text, end_text = validate_internal_time(handle, path)
        required = {
            "event_parent_group_id",
            "event_lat",
            "event_lon",
            "group_id",
            "group_parent_flash_id",
            "group_quality_flag",
            "flash_id",
            "flash_quality_flag",
        }
        missing = sorted(required - set(handle.keys()))
        if missing:
            raise ValueError(f"GLM required arrays missing ({missing}): {path}")
        event_lengths = {
            handle[name].shape for name in required if name.startswith("event_")
        }
        group_lengths = {
            handle[name].shape for name in required if name.startswith("group_")
        }
        flash_lengths = {
            handle[name].shape for name in required if name.startswith("flash_")
        }
        if (
            len(event_lengths) != 1
            or len(group_lengths) != 1
            or len(flash_lengths) != 1
        ):
            raise ValueError(f"GLM hierarchy array lengths mismatch: {path}")
        return {
            "product": "GLM-L2-LCFA",
            "status": "PASS",
            "percent_navigated_L1b_events": navigated,
            "percent_uncorrectable_L0_errors": uncorrectable,
            "target_activity_inspected": False,
            "time_coverage_start": start_text,
            "time_coverage_end": end_text,
        }
