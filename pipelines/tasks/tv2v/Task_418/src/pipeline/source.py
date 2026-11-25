"""Anonymous S3 downloads and immutable native-value crop archives."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import urllib3
from .config import (
    C02_NATIVE_SCALE,
    OUTPUT_SIZE,
    RAW_SUBSET_SCHEMA,
    SOURCE_BUCKET,
    SOURCE_DOWNLOAD_WORKERS,
    TILES,
)
from .inventory import Candidate, FramePair, SourceObject


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _jsonable(value.reshape(-1)[0])
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _scaled_coordinate(dataset: h5py.Dataset, selection: slice) -> np.ndarray:
    raw = dataset[selection].astype(np.float64)
    return raw * float(dataset.attrs["scale_factor"][0]) + float(dataset.attrs["add_offset"][0])


class _VerifiedS3RangeReader(io.RawIOBase):
    """Seekable read-only block cache bound to one immutable S3 object ETag."""

    block_size = 512 * 1024

    def __init__(self, obj: SourceObject) -> None:
        super().__init__()
        self.obj = obj
        self.url = f"https://{SOURCE_BUCKET}.s3.amazonaws.com/{obj.key}"
        self.position = 0
        self.blocks: dict[int, bytes] = {}
        self.http = urllib3.PoolManager(
            num_pools=1,
            maxsize=4,
            block=True,
            cert_reqs="CERT_REQUIRED",
            ca_certs="/etc/ssl/cert.pem",
        )

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self.position + offset
        elif whence == os.SEEK_END:
            position = self.obj.size + offset
        else:
            raise ValueError(f"unsupported seek mode: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def _fetch_block(self, block_index: int) -> bytes:
        if block_index in self.blocks:
            return self.blocks[block_index]
        start = block_index * self.block_size
        end = min(start + self.block_size, self.obj.size) - 1
        if start >= self.obj.size:
            return b""
        expected_range = f"bytes {start}-{end}/{self.obj.size}"
        last_error: Exception | None = None
        for attempt in range(12):
            try:
                response = self.http.request(
                    "GET",
                    self.url,
                    headers={
                        "Range": f"bytes={start}-{end}",
                        "User-Agent": "tv2v-task418/0.1",
                    },
                    timeout=urllib3.Timeout(connect=30, read=60),
                    retries=False,
                )
                payload = response.data
                received_etag = response.headers.get("ETag", "").strip('"')
                received_range = response.headers.get("Content-Range", "")
                if response.status != 206 or received_range != expected_range:
                    raise ValueError(
                        f"unexpected HTTP range response for {self.obj.key}: "
                        f"{response.status} {received_range}"
                    )
                if received_etag != self.obj.etag:
                    raise ValueError(f"source ETag changed: {self.obj.key}")
                if len(payload) != end - start + 1:
                    raise ValueError(f"short byte range for {self.obj.key}")
                self.blocks[block_index] = payload
                return payload
            except Exception as error:
                last_error = error
                if attempt == 11:
                    break
                time.sleep(min(2 ** attempt, 15))
        assert last_error is not None
        raise last_error

    def prefetch(self, block_indexes: set[int]) -> None:
        missing = sorted(index for index in block_indexes if index not in self.blocks)
        with ThreadPoolExecutor(max_workers=min(4, len(missing) or 1)) as pool:
            list(pool.map(self._fetch_block, missing))

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        wanted = min(len(view), max(self.obj.size - self.position, 0))
        written = 0
        while written < wanted:
            block_index = self.position // self.block_size
            block = self._fetch_block(block_index)
            offset = self.position - block_index * self.block_size
            count = min(wanted - written, len(block) - offset)
            if count <= 0:
                break
            view[written:written + count] = block[offset:offset + count]
            self.position += count
            written += count
        return written

    def close(self) -> None:
        self.blocks.clear()
        self.http.clear()
        super().close()


def _blocks_for_selection(
    dataset: h5py.Dataset,
    row: slice | None,
    column: slice | None,
    *,
    block_size: int,
) -> set[int]:
    blocks: set[int] = set()
    if dataset.chunks is not None:
        if row is None or column is None or len(dataset.chunks) != 2:
            raise ValueError(f"unsupported chunked source dataset: {dataset.name}")
        row_step, column_step = dataset.chunks
        row_starts = range((row.start // row_step) * row_step, row.stop, row_step)
        column_starts = range(
            (column.start // column_step) * column_step, column.stop, column_step
        )
        for row_start in row_starts:
            for column_start in column_starts:
                info = dataset.id.get_chunk_info_by_coord((row_start, column_start))
                if info.byte_offset is None or info.size <= 0:
                    raise ValueError(f"unallocated source chunk: {dataset.name}")
                first = info.byte_offset // block_size
                last = (info.byte_offset + info.size - 1) // block_size
                blocks.update(range(first, last + 1))
        return blocks
    offset = dataset.id.get_offset()
    if offset is None or offset < 0:
        raise ValueError(f"source dataset has no readable file offset: {dataset.name}")
    byte_count = dataset.size * dataset.dtype.itemsize
    if byte_count:
        blocks.update(range(offset // block_size, (offset + byte_count - 1) // block_size + 1))
    return blocks


def _read_object_crop(obj: SourceObject, row: slice, column: slice) -> dict[str, Any]:
    with _VerifiedS3RangeReader(obj) as reader:
        with h5py.File(reader, "r") as handle:
            required_blocks: set[int] = set()
            required_blocks.update(
                _blocks_for_selection(
                    handle["Rad"], row, column, block_size=reader.block_size
                )
            )
            required_blocks.update(
                _blocks_for_selection(
                    handle["DQF"], row, column, block_size=reader.block_size
                )
            )
            for name in ("x", "y", "time_bounds_rows"):
                required_blocks.update(
                    _blocks_for_selection(
                        handle[name], None, None, block_size=reader.block_size
                    )
                )
            reader.prefetch(required_blocks)
            rad = handle["Rad"][row, column].astype(np.int16, copy=False)
            dqf = handle["DQF"][row, column].astype(np.int8, copy=False)
            x = _scaled_coordinate(handle["x"], column)
            y = _scaled_coordinate(handle["y"], row)
            row_times = handle["time_bounds_rows"][row, :].astype(np.float64, copy=False)
            calibration = {
                "rad_scale_factor": float(handle["Rad"].attrs["scale_factor"][0]),
                "rad_add_offset": float(handle["Rad"].attrs["add_offset"][0]),
                "rad_fill_value": int(handle["Rad"].attrs["_FillValue"][0]),
                "rad_units": _jsonable(handle["Rad"].attrs["units"]),
            }
            for name in (
                "kappa0", "planck_fk1", "planck_fk2", "planck_bc1", "planck_bc2",
                "earth_sun_distance_anomaly_in_AU", "esun",
            ):
                if name in handle:
                    calibration[name] = float(handle[name][()])
            projection = {
                key: _jsonable(value)
                for key, value in handle["goes_imager_projection"].attrs.items()
            }
            root = {
                key: _jsonable(handle.attrs[key])
                for key in (
                    "dataset_name", "date_created", "time_coverage_start",
                    "time_coverage_end", "spatial_resolution", "orbital_slot",
                    "platform_ID", "instrument_type",
                )
                if key in handle.attrs
            }
            return {
                "rad": rad,
                "dqf": dqf,
                "x": x,
                "y": y,
                "row_times": row_times,
                "calibration": calibration,
                "projection": projection,
                "root": root,
            }


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _zip_write(handle: zipfile.ZipFile, name: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    handle.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def _candidate_digest(candidate: Candidate) -> str:
    payload = json.dumps(candidate.as_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def raw_paths(raw_root: Path, candidate: Candidate) -> tuple[Path, Path]:
    return raw_root / f"{candidate.sample_id}.zip", raw_root / f"{candidate.sample_id}.json"


def _record_from_archive(
    archive: Path, candidate: Candidate, *, archive_sha256: str | None = None
) -> dict[str, Any]:
    with zipfile.ZipFile(archive) as handle:
        if handle.testzip() is not None:
            raise ValueError(f"raw subset ZIP CRC failure: {candidate.sample_id}")
        manifest = json.loads(handle.read("manifest.json"))
    candidate_digest = _candidate_digest(candidate)
    if (
        manifest.get("candidate_digest") != candidate_digest
        or manifest.get("frame_count") != len(candidate.frame_pairs)
    ):
        raise ValueError(f"raw subset manifest mismatch: {candidate.sample_id}")
    return {
        "schema": RAW_SUBSET_SCHEMA,
        "sample_id": candidate.sample_id,
        "candidate_digest": candidate_digest,
        "bytes": archive.stat().st_size,
        "sha256": archive_sha256 or sha256_file(archive),
        "source_object_count": len(candidate.frame_pairs) * 2,
        "status": "created",
    }


def _write_sidecar_create_only(sidecar: Path, record: dict[str, Any]) -> None:
    temporary = tempfile.NamedTemporaryFile(
        prefix=f".{sidecar.stem}.", suffix=".json.tmp", dir=sidecar.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(
                (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
                .encode("utf-8")
            )
        if sidecar.exists():
            raise FileExistsError(f"refusing to overwrite: {sidecar}")
        os.rename(temporary_path, sidecar)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_raw_archive(raw_root: Path, candidate: Candidate) -> dict[str, Any]:
    archive, sidecar = raw_paths(raw_root, candidate)
    if not archive.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"raw subset incomplete: {candidate.sample_id}")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    if record.get("schema") != RAW_SUBSET_SCHEMA or record.get("candidate_digest") != _candidate_digest(candidate):
        raise ValueError(f"raw subset identity mismatch: {candidate.sample_id}")
    if record.get("bytes") != archive.stat().st_size or record.get("sha256") != sha256_file(archive):
        raise ValueError(f"raw subset hash mismatch: {candidate.sample_id}")
    with zipfile.ZipFile(archive) as handle:
        if handle.testzip() is not None:
            raise ValueError(f"raw subset ZIP CRC failure: {candidate.sample_id}")
        manifest = json.loads(handle.read("manifest.json"))
    if manifest.get("candidate_digest") != record["candidate_digest"] or manifest.get("frame_count") != len(candidate.frame_pairs):
        raise ValueError(f"raw subset manifest mismatch: {candidate.sample_id}")
    return record


def extract_raw_candidate(
    candidate: Candidate,
    *,
    raw_root: Path,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    raw_root.mkdir(parents=True, exist_ok=True)
    archive, sidecar = raw_paths(raw_root, candidate)
    if archive.exists() and not sidecar.exists():
        recovered = _record_from_archive(archive, candidate)
        _write_sidecar_create_only(sidecar, recovered)
        return {**recovered, "status": "recovered-valid"}
    if archive.exists() or sidecar.exists():
        return {**validate_raw_archive(raw_root, candidate), "status": "skipped-valid"}
    tile = TILES[candidate.tile_id]
    c13_row = slice(tile.c13_row_start, tile.c13_row_start + OUTPUT_SIZE)
    c13_column = slice(tile.c13_column_start, tile.c13_column_start + OUTPUT_SIZE)
    c02_row = slice(tile.c02_row_start, tile.c02_row_start + OUTPUT_SIZE * C02_NATIVE_SCALE)
    c02_column = slice(tile.c02_column_start, tile.c02_column_start + OUTPUT_SIZE * C02_NATIVE_SCALE)
    temporary = tempfile.NamedTemporaryFile(prefix=f".{candidate.sample_id}.", suffix=".tmp", dir=raw_root, delete=False)
    temporary_path = Path(temporary.name)
    temporary.close()
    frames: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(temporary_path, "w", allowZip64=True) as zipped:
            def read_pair(pair: FramePair) -> tuple[dict[str, Any], dict[str, Any]]:
                return (
                    _read_object_crop(pair.input_object, c02_row, c02_column),
                    _read_object_crop(pair.target_object, c13_row, c13_column),
                )

            with ThreadPoolExecutor(
                max_workers=SOURCE_DOWNLOAD_WORKERS, thread_name_prefix="task418-source"
            ) as pool:
                pair_results = pool.map(read_pair, candidate.frame_pairs)
                for index, (pair, result) in enumerate(zip(candidate.frame_pairs, pair_results)):
                    frame_record: dict[str, Any] = {
                        "index": index, "scan_start": pair.scan_start, "channels": {}
                    }
                    for role, obj, row, column, item in (
                        ("C02", pair.input_object, c02_row, c02_column, result[0]),
                        ("C13", pair.target_object, c13_row, c13_column, result[1]),
                    ):
                        prefix = f"frames/{index:03d}/{role}"
                        for array_name in ("rad", "dqf", "row_times"):
                            _zip_write(zipped, f"{prefix}_{array_name}.npy", _npy_bytes(item[array_name]))
                        if index == 0:
                            _zip_write(zipped, f"grid/{role}_x.npy", _npy_bytes(item["x"]))
                            _zip_write(zipped, f"grid/{role}_y.npy", _npy_bytes(item["y"]))
                        frame_record["channels"][role] = {
                            "source": obj.as_dict(),
                            "calibration": item["calibration"],
                            "projection": item["projection"],
                            "root": item["root"],
                            "crop": {
                                "row_start": row.start, "row_stop": row.stop,
                                "column_start": column.start, "column_stop": column.stop,
                            },
                        }
                    frames.append(frame_record)
                    if progress is not None:
                        progress(index + 1, len(candidate.frame_pairs))
            manifest = {
                "schema": RAW_SUBSET_SCHEMA,
                "candidate_digest": _candidate_digest(candidate),
                "sample_id": candidate.sample_id,
                "frame_count": len(frames),
                "native_values_unmodified": True,
                "candidate": candidate.as_dict(),
                "frames": frames,
            }
            _zip_write(zipped, "manifest.json", json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n")
        digest = sha256_file(temporary_path)
        record = _record_from_archive(temporary_path, candidate, archive_sha256=digest)
        os.rename(temporary_path, archive)
        _write_sidecar_create_only(sidecar, record)
        return record
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def read_npy(zipped: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(zipped.read(name)), allow_pickle=False)
