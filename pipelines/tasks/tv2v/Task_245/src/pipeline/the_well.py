"""Content-addressed selective acquisition from a pinned public The Well shard."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

import h5py
import numpy as np
import requests

from .config import (
    DATASET_SLUG,
    DOMAIN_MAX,
    DOMAIN_MIN,
    GRID_SIZE,
    GRID_SPACING,
    SOURCE_TIME_MAX,
    SOURCE_TIME_MIN,
    SOURCE_TIME_STEP,
    SOURCE_TIME_STEPS,
    source_url,
)
from .manifest import canonical_json, sha256_file, sha256_value


QUERY_IDENTITY_EXCLUDED = {"query_id", "query_sha256"}


class RangeHTTPFile(io.RawIOBase):
    """Minimal seekable file backed by HTTP byte ranges."""

    def __init__(
        self,
        url: str,
        expected_bytes: int,
        *,
        timeout_seconds: float = 1000.0,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__()
        self._session = session or requests.Session()
        self._timeout_seconds = timeout_seconds
        self._position = 0
        self.range_requests = 0
        self.range_response_bytes = 0
        try:
            response = self._session.get(
                url,
                headers={"Range": "bytes=0-0"},
                timeout=timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException:
            raise ValueError("The Well source probe failed") from None
        content_range = response.headers.get("Content-Range", "")
        if response.status_code != 206 or "/" not in content_range:
            raise ValueError("The Well source does not support HTTP byte ranges")
        try:
            actual_bytes = int(content_range.rsplit("/", 1)[1])
        except ValueError:
            raise ValueError("The Well source returned an invalid Content-Range") from None
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"The Well shard byte count {actual_bytes} differs from {expected_bytes}"
            )
        self._url = response.url
        self._size = actual_bytes
        self.range_requests = 1
        self.range_response_bytes = len(response.content)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"unsupported seek mode: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self._position = position
        return position

    def readinto(self, buffer: Any) -> int:
        requested = len(buffer)
        if requested == 0 or self._position >= self._size:
            return 0
        end = min(self._size - 1, self._position + requested - 1)
        try:
            response = self._session.get(
                self._url,
                headers={"Range": f"bytes={self._position}-{end}"},
                timeout=self._timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException:
            raise ValueError("The Well source range request failed") from None
        expected = end - self._position + 1
        if response.status_code != 206 or len(response.content) != expected:
            raise ValueError("The Well source returned an incomplete byte range")
        buffer[:expected] = response.content
        self._position += expected
        self.range_requests += 1
        self.range_response_bytes += expected
        return expected

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self._size - self._position
        buffer = bytearray(size)
        count = self.readinto(buffer)
        return bytes(buffer[:count])


def query_descriptor(query: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in query.items() if key not in QUERY_IDENTITY_EXCLUDED}


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_decode(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _coordinate_summary(values: np.ndarray) -> dict[str, Any]:
    contiguous = np.ascontiguousarray(values, dtype=np.float32)
    diffs = np.diff(contiguous.astype(np.float64))
    # Coordinates are stored as float32 linspace values, so adjacent differences
    # vary by a few ULPs even though the declared grid is uniform.
    if len(diffs) and not np.allclose(diffs, diffs[0], rtol=1e-5, atol=1e-8):
        raise ValueError("The Well coordinate grid is not uniform")
    return {
        "count": len(contiguous),
        "first": round(float(contiguous[0]), 12),
        "last": round(float(contiguous[-1]), 12),
        "spacing": round(float(diffs[0]), 12) if len(diffs) else None,
        "float32_sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
    }


def normalize_velocity_axes(source_velocity: np.ndarray) -> np.ndarray:
    """Convert official time,x,y,z,component order to time,z,y,x,component."""
    value = np.asarray(source_velocity, dtype=np.float32)
    if value.ndim != 5 or value.shape[-1] != 3:
        raise ValueError(f"unexpected source velocity shape: {value.shape}")
    return np.ascontiguousarray(value.transpose(0, 3, 2, 1, 4), dtype=np.float32)


def read_trajectory(
    stream: BinaryIO,
    query: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read one trajectory and normalize axes to time,z,y,x,component."""
    with h5py.File(stream, "r") as source:
        if _decode(source.attrs.get("dataset_name")) != DATASET_SLUG:
            raise ValueError("The Well dataset_name attribute does not match")
        if _decode(source.attrs.get("grid_type")) != "cartesian":
            raise ValueError("The Well source grid must be cartesian")
        if int(source.attrs.get("n_spatial_dims", -1)) != 3:
            raise ValueError("The Well source must have three spatial dimensions")
        if int(source.attrs.get("n_trajectories", -1)) != int(
            query["trajectory_count_in_shard"]
        ):
            raise ValueError("The Well source trajectory count does not match")
        spatial_dims = [_decode(value) for value in source["dimensions"].attrs["spatial_dims"]]
        if spatial_dims != ["x", "y", "z"]:
            raise ValueError(f"unexpected The Well spatial axes: {spatial_dims}")
        coordinates = {
            name: np.asarray(source[f"dimensions/{name}"][:], dtype=np.float32)
            for name in ("time", "x", "y", "z")
        }
        expected_lengths = {
            "time": SOURCE_TIME_STEPS,
            "x": GRID_SIZE,
            "y": GRID_SIZE,
            "z": GRID_SIZE,
        }
        if {key: len(value) for key, value in coordinates.items()} != expected_lengths:
            raise ValueError("The Well coordinate lengths do not match the frozen scope")
        summaries = {key: _coordinate_summary(value) for key, value in coordinates.items()}
        if not np.isclose(summaries["time"]["first"], SOURCE_TIME_MIN) or not np.isclose(
            summaries["time"]["last"], SOURCE_TIME_MAX
        ):
            raise ValueError("The Well time coordinate does not match the frozen scope")
        for axis in ("x", "y", "z"):
            if not np.isclose(summaries[axis]["first"], DOMAIN_MIN) or not np.isclose(
                summaries[axis]["last"], DOMAIN_MAX
            ):
                raise ValueError("The Well spatial domain does not match the frozen scope")
            if not np.isclose(summaries[axis]["spacing"], GRID_SPACING):
                raise ValueError("The Well grid spacing does not match the frozen scope")
        if not np.isclose(summaries["time"]["spacing"], SOURCE_TIME_STEP):
            raise ValueError("The Well time spacing does not match the frozen scope")
        field = source[query["hdf5_dataset"]]
        expected_source_shape = (
            int(query["trajectory_count_in_shard"]),
            SOURCE_TIME_STEPS,
            GRID_SIZE,
            GRID_SIZE,
            GRID_SIZE,
            3,
        )
        if field.shape != expected_source_shape or field.dtype != np.dtype("float32"):
            raise ValueError(
                f"The Well velocity field {field.shape}/{field.dtype} differs from "
                f"{expected_source_shape}/float32"
            )
        if field.chunks is not None:
            raise ValueError("The frozen The Well velocity field unexpectedly became chunked")
        field_names = [_decode(value) for value in field.parent.attrs["field_names"]]
        if field_names != ["velocity"]:
            raise ValueError(f"unexpected vector fields: {field_names}")
        source_velocity = np.asarray(
            field[int(query["trajectory_index"]), :, :, :, :, :],
            dtype=np.float32,
        )
    # Official source order after trajectory indexing is time,x,y,z,component.
    velocity = normalize_velocity_axes(source_velocity)
    expected_normalized_shape = (SOURCE_TIME_STEPS, GRID_SIZE, GRID_SIZE, GRID_SIZE, 3)
    if velocity.shape != expected_normalized_shape:
        raise ValueError(f"normalized velocity shape differs from {expected_normalized_shape}")
    if not np.isfinite(velocity).all():
        raise ValueError("The Well velocity contains non-finite values")
    return velocity, summaries


def _atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(canonical_json(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def validate_inventory_record(record: dict[str, Any], raw_root: Path) -> np.ndarray:
    if record.get("schema_version") != "task245-the-well-raw/1":
        raise ValueError("raw inventory schema mismatch")
    if sha256_value(record["query"]) != record["query_sha256"]:
        raise ValueError(f"raw query descriptor mismatch: {record.get('query_id')}")
    if record["query_id"] != record["query_sha256"][:24]:
        raise ValueError(f"raw query ID mismatch: {record.get('query_id')}")
    if record["source_shard_sha256"] != record["query"]["source_shard_sha256"]:
        raise ValueError("raw source-shard digest does not match its query")
    if record["source_shard_bytes"] != record["query"]["source_shard_bytes"]:
        raise ValueError("raw source-shard byte count does not match its query")
    if record["source_url"] != source_url(record["query"]["source_path"]):
        raise ValueError("raw source URL is not revision-pinned and canonical")
    relative_path = Path(record["relative_path"])
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("raw inventory path must be relative and contained")
    if relative_path.as_posix() != f"trajectories/{record['query_id']}.npy":
        raise ValueError("raw inventory path is not canonical")
    path = raw_root / relative_path
    if not path.is_file():
        raise ValueError(f"raw trajectory is missing: {path}")
    if sha256_file(path) != record["npy_sha256"]:
        raise ValueError(f"raw trajectory digest mismatch: {path}")
    if path.stat().st_size != record["npy_bytes"]:
        raise ValueError(f"raw trajectory byte count mismatch: {path}")
    velocity = np.load(path, allow_pickle=False)
    expected_shape = (SOURCE_TIME_STEPS, GRID_SIZE, GRID_SIZE, GRID_SIZE, 3)
    if tuple(velocity.shape) != expected_shape or record["shape"] != list(expected_shape):
        raise ValueError(f"raw trajectory shape mismatch: {path}")
    if velocity.dtype != np.dtype("float32") or record["dtype"] != "float32":
        raise ValueError(f"raw trajectory must use float32: {path}")
    contiguous = np.ascontiguousarray(velocity, dtype=np.float32)
    if hashlib.sha256(contiguous.tobytes()).hexdigest() != record["array_sha256"]:
        raise ValueError(f"raw array content digest mismatch: {path}")
    if not np.isfinite(contiguous).all():
        raise ValueError(f"raw trajectory contains non-finite values: {path}")
    return contiguous


def acquire_query(
    query: dict[str, Any],
    output_root: Path,
    *,
    source_root: Path | None = None,
    verify_local_shard: bool = True,
    timeout_seconds: float = 1000.0,
    session: requests.Session | None = None,
) -> tuple[str, dict[str, Any]]:
    """Select one public trajectory or validate its existing normalized result."""
    descriptor = query_descriptor(query)
    if sha256_value(descriptor) != query["query_sha256"]:
        raise ValueError(f"query descriptor digest mismatch: {query.get('query_id')}")
    data_path = output_root / "trajectories" / f"{query['query_id']}.npy"
    sidecar_path = output_root / "trajectories" / f"{query['query_id']}.query.json"
    if data_path.exists() or sidecar_path.exists():
        if not data_path.is_file() or not sidecar_path.is_file():
            raise ValueError(f"partial raw query destination: {query['query_id']}")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        validate_inventory_record(sidecar, output_root)
        if sidecar["query_sha256"] != query["query_sha256"]:
            raise ValueError(f"raw query identity collision: {query['query_id']}")
        return "skipped", sidecar

    source_stream: BinaryIO
    range_file: RangeHTTPFile | None = None
    if source_root is not None:
        local_path = source_root / query["source_path"]
        if not local_path.is_file():
            raise ValueError(f"local The Well shard is missing: {local_path}")
        if local_path.stat().st_size != int(query["source_shard_bytes"]):
            raise ValueError(f"local The Well shard byte count mismatch: {local_path}")
        if verify_local_shard and sha256_file(local_path) != query["source_shard_sha256"]:
            raise ValueError(f"local The Well shard digest mismatch: {local_path}")
        source_stream = local_path.open("rb")
    else:
        range_file = RangeHTTPFile(
            source_url(query["source_path"]),
            int(query["source_shard_bytes"]),
            timeout_seconds=timeout_seconds,
            session=session,
        )
        source_stream = range_file
    try:
        velocity, coordinates = read_trajectory(source_stream, query)
    finally:
        source_stream.close()
    _atomic_save_npy(data_path, velocity)
    record = {
        "schema_version": "task245-the-well-raw/1",
        "query_id": query["query_id"],
        "query_sha256": query["query_sha256"],
        "query": descriptor,
        "source_url": source_url(query["source_path"]),
        "source_shard_sha256": query["source_shard_sha256"],
        "source_shard_bytes": query["source_shard_bytes"],
        "relative_path": f"trajectories/{query['query_id']}.npy",
        "npy_sha256": sha256_file(data_path),
        "npy_bytes": data_path.stat().st_size,
        "array_sha256": hashlib.sha256(velocity.tobytes()).hexdigest(),
        "shape": list(velocity.shape),
        "dtype": str(velocity.dtype),
        "normalized_axis_order": "time,z,y,x,component(x,y,z)",
        "coordinates": coordinates,
        "range_request_count": range_file.range_requests if range_file else None,
        "range_response_bytes": range_file.range_response_bytes if range_file else None,
    }
    _atomic_write_json(sidecar_path, record)
    validate_inventory_record(record, output_root)
    return "written", record
