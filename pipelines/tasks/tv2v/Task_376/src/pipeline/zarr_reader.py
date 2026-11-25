"""Minimal fail-closed Zarr v2 reader for the pinned WeatherBench 2 arrays."""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from typing import Any

import numpy as np
from numcodecs import get_codec

from .candidates import EPOCH, Candidate
from .config import (
    EXPECTED_LATITUDE_COUNT,
    EXPECTED_LEVELS_HPA,
    EXPECTED_LONGITUDE_COUNT,
    EXPECTED_TIME_COUNT,
    G0_M_S2,
    PRESSURE_LEVEL_HPA,
    STEP_HOURS,
    UPSTREAM_ZMETADATA_SHA256,
)
from .storage import ObjectReceipt, ObjectStore


class WeatherBenchReader:
    def __init__(self, root: str):
        self.store = ObjectStore(root)
        zmetadata_bytes, _ = self.store.read_bytes(".zmetadata")
        observed = hashlib.sha256(zmetadata_bytes).hexdigest()
        if observed != UPSTREAM_ZMETADATA_SHA256:
            raise ValueError(f"pinned .zmetadata digest mismatch: {observed}")
        self.metadata = json.loads(zmetadata_bytes)["metadata"]
        self.time = self._read_1d("time")
        self.level = self._read_1d("level")
        self.longitude = self._read_1d("longitude")
        self.latitude = self._read_1d("latitude")
        self._validate_contract()
        self.level_index = int(np.where(self.level == PRESSURE_LEVEL_HPA)[0][0])

    def _array(self, name: str) -> dict[str, Any]:
        return self.metadata[f"{name}/.zarray"]

    def _attrs(self, name: str) -> dict[str, Any]:
        return self.metadata[f"{name}/.zattrs"]

    def _decode(self, name: str, chunk_key: str, expected_shape: tuple[int, ...]):
        spec = self._array(name)
        compressed, details = self.store.read_bytes(f"{name}/{chunk_key}")
        raw = get_codec(spec["compressor"]).decode(compressed)
        values = np.frombuffer(raw, dtype=np.dtype(spec["dtype"]))
        expected_size = int(np.prod(expected_shape))
        if values.size != expected_size:
            raise ValueError(
                f"{name}/{chunk_key} decoded {values.size}, expected {expected_size}"
            )
        receipt = ObjectReceipt(
            relative_path=f"{name}/{chunk_key}",
            byte_count=len(compressed),
            sha256=hashlib.sha256(compressed).hexdigest(),
            version_id=details["version_id"],
            etag=details["etag"],
        )
        return values.reshape(expected_shape), receipt

    def _read_1d(self, name: str) -> np.ndarray:
        spec = self._array(name)
        length = int(spec["shape"][0])
        chunk = int(spec["chunks"][0])
        parts: list[np.ndarray] = []
        for index, start in enumerate(range(0, length, chunk)):
            size = min(chunk, length - start)
            value, _ = self._decode(name, str(index), (size,))
            parts.append(value)
        return np.concatenate(parts)

    def _validate_contract(self) -> None:
        if self.time.shape != (EXPECTED_TIME_COUNT,):
            raise ValueError("WeatherBench time coordinate count drift")
        if not np.array_equal(np.diff(self.time), np.full(len(self.time) - 1, STEP_HOURS)):
            raise ValueError("WeatherBench time coordinate is not exact 6-hour cadence")
        if self.level.tolist() != EXPECTED_LEVELS_HPA:
            raise ValueError(f"pressure-level coordinate drift: {self.level.tolist()}")
        if self.longitude.shape != (EXPECTED_LONGITUDE_COUNT,):
            raise ValueError("longitude coordinate count drift")
        if self.latitude.shape != (EXPECTED_LATITUDE_COUNT,):
            raise ValueError("latitude coordinate count drift")
        if not np.allclose(self.longitude, np.arange(0.0, 360.0, 1.5), atol=1e-9):
            raise ValueError("longitude coordinate drift")
        if not np.allclose(self.latitude, np.arange(-90.0, 90.0001, 1.5), atol=1e-9):
            raise ValueError("latitude coordinate drift")
        if self._attrs("geopotential").get("units") != "m**2 s**-2":
            raise ValueError("geopotential unit drift")
        if self._attrs("2m_temperature").get("units") != "K":
            raise ValueError("2m_temperature unit drift")
        if self._array("geopotential")["shape"] != [93544, 13, 240, 121]:
            raise ValueError("geopotential shape drift")
        if self._array("2m_temperature")["shape"] != [93544, 240, 121]:
            raise ValueError("2m_temperature shape drift")

    def read_window(
        self, candidate: Candidate
    ) -> tuple[np.ndarray, np.ndarray, list[ObjectReceipt]]:
        expected_indices = np.arange(
            candidate.time_index_start, candidate.time_index_end + 1, dtype=np.int64
        )
        expected_hours = expected_indices * STEP_HOURS
        observed_hours = self.time[expected_indices]
        if not np.array_equal(observed_hours, expected_hours):
            raise ValueError("candidate timestamps do not match raw time coordinate")
        timestamps = tuple(
            (EPOCH + timedelta(hours=int(value))).strftime("%Y-%m-%dT%H:%M:%SZ")
            for value in observed_hours
        )
        if timestamps != candidate.timestamps_utc:
            raise ValueError("candidate timestamp list drift")

        geo_parts: list[np.ndarray] = []
        t2m_parts: list[np.ndarray] = []
        receipts: list[ObjectReceipt] = []
        first_chunk = candidate.time_index_start // 8
        last_chunk = candidate.time_index_end // 8
        for chunk_index in range(first_chunk, last_chunk + 1):
            geo, geo_receipt = self._decode(
                "geopotential", f"{chunk_index}.0.0.0", (8, 13, 240, 121)
            )
            t2m, t2m_receipt = self._decode(
                "2m_temperature", f"{chunk_index}.0.0", (8, 240, 121)
            )
            geo_parts.append(geo[:, self.level_index, :, :])
            t2m_parts.append(t2m)
            receipts.extend((geo_receipt, t2m_receipt))
        z500 = np.concatenate(geo_parts, axis=0)
        t2m = np.concatenate(t2m_parts, axis=0)
        offset = candidate.time_index_start - first_chunk * 8
        z500 = z500[offset : offset + 16]
        t2m = t2m[offset : offset + 16]
        if z500.shape != (16, 240, 121) or t2m.shape != (16, 240, 121):
            raise ValueError("decoded window shape mismatch")
        if not np.isfinite(z500).all() or not np.isfinite(t2m).all():
            raise ValueError("formal window contains NaN or infinite values")
        z500_meters = np.ascontiguousarray(z500 / G0_M_S2, dtype=np.float32)
        t2m_celsius = np.ascontiguousarray(t2m - 273.15, dtype=np.float32)
        return z500_meters, t2m_celsius, receipts
