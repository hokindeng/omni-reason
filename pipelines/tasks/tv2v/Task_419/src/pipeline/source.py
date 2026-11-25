"""Validate the frozen MRMS source packet and decode cropped reflectivity."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release

from .config import (
    ALL_KEYS_SHA256,
    CONFIRMATION_SHA256,
    RAW_MANIFEST_SHA256,
    SOURCE_LOCK_SHA256,
    SOURCE_PREFIX,
    TOTAL_FRAMES,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_utc(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp lacks timezone: {value}")
    return parsed.astimezone(dt.timezone.utc)


def load_source_packet(
    source_lock_path: Path,
    confirmation_path: Path,
    raw_manifest_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    expected = (
        (source_lock_path, SOURCE_LOCK_SHA256),
        (confirmation_path, CONFIRMATION_SHA256),
        (raw_manifest_path, RAW_MANIFEST_SHA256),
    )
    for path, digest in expected:
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"frozen source record missing or changed: {path}")
    source_lock = json.loads(source_lock_path.read_text(encoding="utf-8"))
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if confirmation.get("confirmed_manifest", {}).get("sha256") != SOURCE_LOCK_SHA256:
        raise ValueError("Owner confirmation does not bind the frozen source lock")
    if raw_manifest.get("confirmed_source_lock", {}).get("sha256") != SOURCE_LOCK_SHA256:
        raise ValueError("raw manifest does not bind the frozen source lock")
    if raw_manifest.get("status") != "GATE_B_RAW_VERIFIED":
        raise ValueError("raw manifest is not verified")

    windows = source_lock.get("selection", {}).get("windows")
    if not isinstance(windows, list) or len(windows) != 24:
        raise ValueError("frozen source lock must contain exactly 24 windows")
    objects = [obj for window in windows for obj in window.get("objects", [])]
    keys = [obj.get("key") for obj in objects]
    if len(objects) != 1152 or len(set(keys)) != 1152:
        raise ValueError("frozen source lock must contain 1,152 unique objects")
    if any(not isinstance(key, str) or not key.startswith(SOURCE_PREFIX) for key in keys):
        raise ValueError("source key escaped the frozen MRMS product prefix")
    if hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest() != ALL_KEYS_SHA256:
        raise ValueError("source key order or identity changed")

    raw_objects = raw_manifest.get("objects")
    if not isinstance(raw_objects, list) or len(raw_objects) != 1152:
        raise ValueError("raw manifest object count mismatch")
    raw_by_key = {obj.get("key"): obj for obj in raw_objects}
    if len(raw_by_key) != 1152 or set(raw_by_key) != set(keys):
        raise ValueError("raw manifest object set differs from the source lock")

    ordered = sorted(windows, key=lambda row: (_parse_utc(row["first_timestamp_utc"]), row["window_id"]))
    if len({row["window_id"] for row in ordered}) != 24:
        raise ValueError("window IDs are not unique")
    prior_end: dt.datetime | None = None
    for window in ordered:
        current = window.get("objects")
        if not isinstance(current, list) or len(current) != TOTAL_FRAMES:
            raise ValueError(f"window does not contain 48 frames: {window.get('window_id')}")
        times = [_parse_utc(obj["timestamp_utc"]) for obj in current]
        deltas = [int((right - left).total_seconds()) for left, right in zip(times, times[1:])]
        if not all(110 <= value <= 130 for value in deltas):
            raise ValueError(f"cadence escaped 110-130 seconds: {window['window_id']}")
        if prior_end is not None and times[0] <= prior_end:
            raise ValueError("frozen windows overlap")
        prior_end = times[-1]
        for index, obj in enumerate(current):
            role = "input" if index < 24 else "target"
            role_index = index if index < 24 else index - 24
            if (
                obj.get("frame_index") != index
                or obj.get("role") != role
                or obj.get("role_frame_index") != role_index
            ):
                raise ValueError(f"frame role/index mismatch: {window['window_id']}:{index}")
    return ordered, raw_by_key


def raw_path(raw_root: Path, obj: dict[str, Any]) -> Path:
    return raw_root / obj["window_id"] / Path(obj["key"]).name


def verify_raw_packet(
    windows: list[dict[str, Any]],
    raw_by_key: dict[str, dict[str, Any]],
    raw_root: Path,
) -> dict[str, Any]:
    total_bytes = 0
    checked = 0
    for window in windows:
        for locked in window["objects"]:
            record = raw_by_key[locked["key"]]
            path = raw_path(raw_root, locked)
            if not path.is_file() or path.stat().st_size != locked["size"]:
                raise ValueError(f"raw object missing or wrong size: {path}")
            if sha256_file(path) != record["compressed_sha256"]:
                raise ValueError(f"raw object SHA-256 changed: {path}")
            total_bytes += path.stat().st_size
            checked += 1
    return {"object_count": checked, "compressed_bytes": total_bytes, "status": "PASS"}


def decode_crop(
    path: Path,
    crop: dict[str, float],
    expected_timestamp: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        message = handle.read()
    gid = codes_new_from_message(message)
    if gid is None:
        raise ValueError(f"cannot decode GRIB2: {path}")
    try:
        metadata = {
            "edition": int(codes_get(gid, "edition")),
            "discipline": int(codes_get(gid, "discipline")),
            "parameter_category": int(codes_get(gid, "parameterCategory")),
            "parameter_number": int(codes_get(gid, "parameterNumber")),
            "type_of_first_fixed_surface": int(codes_get(gid, "typeOfFirstFixedSurface")),
            "grid_type": str(codes_get(gid, "gridType")),
            "ni": int(codes_get(gid, "Ni")),
            "nj": int(codes_get(gid, "Nj")),
            "latitude_first": float(codes_get(gid, "latitudeOfFirstGridPointInDegrees")),
            "longitude_first": float(codes_get(gid, "longitudeOfFirstGridPointInDegrees")),
            "latitude_last": float(codes_get(gid, "latitudeOfLastGridPointInDegrees")),
            "longitude_last": float(codes_get(gid, "longitudeOfLastGridPointInDegrees")),
            "i_increment": float(codes_get(gid, "iDirectionIncrementInDegrees")),
            "j_increment": float(codes_get(gid, "jDirectionIncrementInDegrees")),
            "i_scans_negatively": int(codes_get(gid, "iScansNegatively")),
            "j_scans_positively": int(codes_get(gid, "jScansPositively")),
            "j_points_are_consecutive": int(codes_get(gid, "jPointsAreConsecutive")),
            "year": int(codes_get(gid, "year")),
            "month": int(codes_get(gid, "month")),
            "day": int(codes_get(gid, "day")),
            "hour": int(codes_get(gid, "hour")),
            "minute": int(codes_get(gid, "minute")),
            "second": int(codes_get(gid, "second")),
        }
        signature = (
            metadata["edition"], metadata["discipline"], metadata["parameter_category"],
            metadata["parameter_number"], metadata["type_of_first_fixed_surface"],
            metadata["grid_type"], metadata["ni"], metadata["nj"],
            metadata["i_scans_negatively"], metadata["j_scans_positively"],
            metadata["j_points_are_consecutive"], metadata["latitude_first"],
            metadata["longitude_first"], metadata["latitude_last"],
            metadata["longitude_last"], metadata["i_increment"], metadata["j_increment"],
        )
        if signature != (
            2, 209, 10, 0, 102, "regular_ll", 7000, 3500, 0, 0, 0,
            54.995, 230.005, 20.005001, 299.994998, 0.01, 0.01,
        ):
            raise ValueError(f"unexpected MRMS GRIB field/grid signature: {signature}")
        embedded = dt.datetime(
            metadata["year"], metadata["month"], metadata["day"], metadata["hour"],
            metadata["minute"], metadata["second"], tzinfo=dt.timezone.utc,
        ).isoformat().replace("+00:00", "Z")
        if embedded != expected_timestamp:
            raise ValueError(f"embedded GRIB timestamp mismatch: {embedded} != {expected_timestamp}")
        values = codes_get_values(gid).reshape(metadata["nj"], metadata["ni"])
    finally:
        codes_release(gid)

    west = crop["west"] % 360.0
    east = crop["east"] % 360.0
    col0 = math.ceil((west - metadata["longitude_first"]) / metadata["i_increment"])
    col1 = math.floor((east - metadata["longitude_first"]) / metadata["i_increment"])
    row0 = math.ceil((metadata["latitude_first"] - crop["north"]) / metadata["j_increment"])
    row1 = math.floor((metadata["latitude_first"] - crop["south"]) / metadata["j_increment"])
    if not (0 <= row0 < row1 < metadata["nj"] and 0 <= col0 < col1 < metadata["ni"]):
        raise ValueError(f"crop outside MRMS grid: rows={row0}:{row1}, cols={col0}:{col1}")
    cropped = values[row0 : row1 + 1, col0 : col1 + 1].astype(np.float32)
    missing = cropped <= -90.0
    geometry = {
        "row0": row0,
        "row1": row1,
        "col0": col0,
        "col1": col1,
        "source_shape": [metadata["nj"], metadata["ni"]],
        "crop_shape": list(cropped.shape),
    }
    return cropped, missing, geometry
