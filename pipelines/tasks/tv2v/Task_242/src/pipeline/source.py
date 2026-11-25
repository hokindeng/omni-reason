"""SEVIR catalog cleaning, event-level splitting, and VIL access."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .config import (
    CATALOG_SHA256,
    ECHO_THRESHOLD,
    FULL_EVENT_FRAMES,
    HEIGHT,
    S3_DATA_PREFIX,
    TEST_BOUNDARY,
    WIDTH,
    WINDOWS,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_for(event_id: str, time_utc: str) -> str:
    """Keep the official test boundary; derive Validation by stable event hash."""
    if time_utc >= TEST_BOUNDARY:
        return "test"
    bucket = int(hashlib.sha256(event_id.encode("utf-8")).hexdigest(), 16) % 10
    return "validation" if bucket == 0 else "train"


def _offsets(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(":"))
    except ValueError as error:
        raise ValueError(f"invalid minute_offsets: {value}") from error


def _is_canonical_offsets(values: tuple[int, ...]) -> bool:
    return len(values) == FULL_EVENT_FRAMES and all(
        later - earlier == 5 for earlier, later in pairwise(values)
    )


def catalog_candidates(catalog_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return deterministic clean VIL events and exclusive rejection counts."""
    if sha256_file(catalog_path) != CATALOG_SHA256:
        raise ValueError("SEVIR catalog SHA-256 mismatch")
    with catalog_path.open(newline="", encoding="utf-8") as handle:
        vil = [row for row in csv.DictReader(handle) if row["img_type"] == "vil"]
    multiplicity = Counter(row["id"] for row in vil)
    reasons: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    for row in vil:
        if float(row["pct_missing"]) != 0.0:
            reasons["pct_missing_nonzero"] += 1
        elif multiplicity[row["id"]] != 1:
            reasons["ambiguous_duplicate_event_id"] += 1
        elif float(row["data_max"]) < ECHO_THRESHOLD:
            reasons["no_catalog_level_valid_echo"] += 1
        elif not _is_canonical_offsets(_offsets(row["minute_offsets"])):
            reasons["noncanonical_49x5min_offsets"] += 1
        elif int(row["size_x"]) != WIDTH or int(row["size_y"]) != HEIGHT:
            reasons["unexpected_geometry"] += 1
        else:
            accepted.append(
                {
                    "event_id": row["id"],
                    "file_name": row["file_name"],
                    "file_index": int(row["file_index"]),
                    "time_utc": row["time_utc"],
                    "minute_offsets": list(_offsets(row["minute_offsets"])),
                    "catalog_data_min": float(row["data_min"]),
                    "catalog_data_max": float(row["data_max"]),
                    "split": split_for(row["id"], row["time_utc"]),
                    "event_type": row["event_type"] or None,
                    "episode_id": row["episode_id"] or None,
                    "ncei_event_id": row["event_id"] or None,
                    "bounds": {
                        "lower_left_latitude": float(row["llcrnrlat"]),
                        "lower_left_longitude": float(row["llcrnrlon"]),
                        "upper_right_latitude": float(row["urcrnrlat"]),
                        "upper_right_longitude": float(row["urcrnrlon"]),
                    },
                }
            )
    accepted.sort(key=lambda row: (row["time_utc"], row["event_id"].encode("utf-8")))
    reasons["eligible_catalog_events"] = len(accepted)
    reasons["total_vil_rows"] = len(vil)
    return accepted, dict(sorted(reasons.items()))


def _decode_identifier(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8").rstrip("\x00")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"S", "U"}:
            return "".join(_decode_identifier(item) for item in value.tolist()).rstrip("\x00")
        return bytes(value.tolist()).decode("utf-8").rstrip("\x00")
    return str(value)


@contextlib.contextmanager
def open_vil(file_name: str, data_root: Path | None = None) -> Iterator[h5py.File]:
    """Open one local HDF5 file or anonymously range-read it from public S3."""
    if data_root is not None:
        with h5py.File(data_root / file_name, "r") as handle:
            yield handle
        return
    try:
        import s3fs
    except ImportError as error:
        raise RuntimeError("install requirements.txt for anonymous SEVIR S3 access") from error
    filesystem = s3fs.S3FileSystem(anon=True, default_fill_cache=False)
    remote = f"{S3_DATA_PREFIX.removeprefix('s3://')}/{file_name}"
    with (
        filesystem.open(remote, "rb", block_size=8 * 1024 * 1024, cache_type="readahead") as raw,
        h5py.File(raw, "r") as handle,
    ):
        yield handle


def read_event(handle: h5py.File, record: dict[str, Any]) -> np.ndarray:
    index = record["file_index"]
    if "vil" not in handle or "id" not in handle:
        raise ValueError(f"missing id/vil datasets in {record['file_name']}")
    observed_id = _decode_identifier(handle["id"][index])
    if observed_id != record["event_id"]:
        raise ValueError(
            f"catalog/HDF5 event mismatch at {record['file_name']}[{index}]: "
            f"{record['event_id']} != {observed_id}"
        )
    frames = np.asarray(handle["vil"][index])
    if frames.shape != (HEIGHT, WIDTH, FULL_EVENT_FRAMES) or frames.dtype != np.uint8:
        raise ValueError(f"unexpected VIL tensor shape/dtype: {frames.shape} {frames.dtype}")
    return frames


def build_clean_manifest(
    catalog_path: Path,
    output_path: Path,
    *,
    data_root: Path | None = None,
    max_events: int | None = None,
    event_ids: set[str] | None = None,
    file_names: set[str] | None = None,
) -> dict[str, Any]:
    """Scan source frames and freeze only windows with echo in Input and Target."""
    events, catalog_audit = catalog_candidates(catalog_path)
    selectors = sum(value is not None for value in (max_events, event_ids, file_names))
    if selectors > 1:
        raise ValueError("max_events, event_ids, and file_names are mutually exclusive")
    if event_ids is not None:
        selected = [event for event in events if event["event_id"] in event_ids]
        missing = event_ids - {event["event_id"] for event in selected}
        if missing:
            raise ValueError(f"unknown or catalog-ineligible event IDs: {sorted(missing)}")
    elif file_names is not None:
        selected = [event for event in events if event["file_name"] in file_names]
        missing = file_names - {event["file_name"] for event in selected}
        if missing:
            raise ValueError(f"unknown or empty VIL files: {sorted(missing)}")
    else:
        selected = events if max_events is None else events[:max_events]
    records: list[dict[str, Any]] = []
    frame_rejections: Counter[str] = Counter()
    by_file: dict[str, list[dict[str, Any]]] = {}
    for event in selected:
        by_file.setdefault(event["file_name"], []).append(event)
    for file_name in sorted(by_file):
        with open_vil(file_name, data_root) as handle:
            for event in sorted(by_file[file_name], key=lambda row: row["file_index"]):
                frames = read_event(handle, event)
                for window_index, (x0, x1, y0, y1) in enumerate(WINDOWS):
                    input_values = frames[:, :, x0:x1]
                    target_values = frames[:, :, y0:y1]
                    input_echo_pixels = int(np.count_nonzero(input_values >= ECHO_THRESHOLD))
                    target_echo_pixels = int(np.count_nonzero(target_values >= ECHO_THRESHOLD))
                    if input_echo_pixels == 0 or target_echo_pixels == 0:
                        if input_echo_pixels == 0 and target_echo_pixels == 0:
                            frame_rejections["no_input_or_target_echo"] += 1
                        elif input_echo_pixels == 0:
                            frame_rejections["no_input_echo"] += 1
                        else:
                            frame_rejections["no_target_echo"] += 1
                        continue
                    records.append(
                        {
                            **event,
                            "window_index": window_index,
                            "input_frame_indices": list(range(x0, x1)),
                            "target_frame_indices": list(range(y0, y1)),
                            "input_max": int(input_values.max()),
                            "target_max": int(target_values.max()),
                            "input_echo_pixels": input_echo_pixels,
                            "target_echo_pixels": target_echo_pixels,
                        }
                    )
    records.sort(
        key=lambda row: (
            row["time_utc"],
            row["event_id"].encode("utf-8"),
            row["window_index"],
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle_out:
        for ordinal, record in enumerate(records):
            handle_out.write(json.dumps({"ordinal": ordinal, **record}, sort_keys=True) + "\n")
    accepted_split_counts = Counter(row["split"] for row in records)
    return {
        "catalog_audit": catalog_audit,
        "scanned_events": len(selected),
        "candidate_windows": len(selected) * len(WINDOWS),
        "accepted_windows": len(records),
        "accepted_events": len({row["event_id"] for row in records}),
        "accepted_split_counts": dict(sorted(accepted_split_counts.items())),
        "frame_rejection_counts": dict(sorted(frame_rejections.items())),
        "selected_file_names": sorted(by_file),
        "manifest": str(output_path),
        "manifest_sha256": sha256_file(output_path),
    }


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if [row.get("ordinal") for row in rows] != list(range(len(rows))):
        raise ValueError("manifest ordinals must be contiguous and zero-based")
    expected_order = sorted(
        rows,
        key=lambda row: (
            row.get("time_utc", ""),
            str(row.get("event_id", "")).encode("utf-8"),
            row.get("window_index", -1),
        ),
    )
    if rows != expected_order:
        raise ValueError("manifest rows are not in canonical order")
    identities: set[tuple[str, int]] = set()
    for row in rows:
        window_index = row.get("window_index")
        if not isinstance(window_index, int) or not 0 <= window_index < len(WINDOWS):
            raise ValueError("manifest has invalid window_index")
        x0, x1, y0, y1 = WINDOWS[window_index]
        if row.get("input_frame_indices") != list(range(x0, x1)):
            raise ValueError("manifest has invalid Input frame indices")
        if row.get("target_frame_indices") != list(range(y0, y1)):
            raise ValueError("manifest has invalid Target frame indices")
        event_id = row.get("event_id")
        time_utc = row.get("time_utc")
        identity = (event_id, window_index)
        if (
            not isinstance(event_id, str)
            or not event_id
            or not isinstance(time_utc, str)
            or row.get("split") != split_for(event_id, time_utc)
            or identity in identities
        ):
            raise ValueError("manifest has invalid event identity or split")
        identities.add(identity)
        if (
            not isinstance(row.get("file_name"), str)
            or not row["file_name"].startswith("vil/")
            or not row["file_name"].endswith(".h5")
            or not isinstance(row.get("file_index"), int)
            or row["file_index"] < 0
        ):
            raise ValueError("manifest has invalid HDF5 source pointer")
        offsets = tuple(row.get("minute_offsets", ()))
        if not _is_canonical_offsets(offsets):
            raise ValueError("manifest has invalid physical minute offsets")
        if (
            not isinstance(row.get("input_max"), int)
            or not isinstance(row.get("target_max"), int)
            or min(row["input_max"], row["target_max"]) < ECHO_THRESHOLD
            or not isinstance(row.get("catalog_data_max"), (int, float))
            or row["catalog_data_max"] < ECHO_THRESHOLD
            or not isinstance(row.get("input_echo_pixels"), int)
            or not isinstance(row.get("target_echo_pixels"), int)
            or min(row["input_echo_pixels"], row["target_echo_pixels"]) <= 0
        ):
            raise ValueError("manifest has invalid echo audit")
    return rows
