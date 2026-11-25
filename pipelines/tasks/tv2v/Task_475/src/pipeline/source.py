"""Frozen Boreas inventory, timestamp pairing, and deterministic roster logic."""

from __future__ import annotations

import bisect
import csv
import gzip
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import boto3
from botocore import UNSIGNED
from botocore.config import Config

from .config import (
    BUCKET,
    CALIBRATION_HASHES_PATH,
    CENSUS_PATH,
    CLIP_LENGTH,
    PAIR_THRESHOLD_US,
    PRIMARY,
    RADAR_PERIOD_TOLERANCE_US,
    RADAR_PERIOD_US,
    REGION,
    RESERVE,
    SELECTION_IDENTITY_DIGEST,
    SOURCE_INVENTORY_DIGEST,
    SOURCE_INVENTORY_PATH,
    SPLIT_BASE,
)


@dataclass(frozen=True)
class Candidate:
    canonical_ordinal: int
    split: str
    split_ordinal: int
    reserve: bool
    sequence: str
    sequence_window_round_index: int
    start_radar_timestamp_us: int
    radar_timestamps_us: tuple[int, ...]
    camera_timestamps_us: tuple[int, ...]
    pair_abs_deltas_us: tuple[int, ...]
    radar_gaps_us: tuple[int, ...]
    camera_pose_speed_mps: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_lf_text_file(path: Path) -> str:
    """Hash canonical LF bytes so Git's Windows checkout conversion is harmless."""
    payload = path.read_bytes().replace(b"\r\n", b"\n")
    return sha256_bytes(payload)


def _semantic_inventory_digest(objects: list[dict[str, Any]]) -> str:
    identity = [
        {
            "key": item["key"],
            "bytes": item["bytes"],
            "etag": item["etag"],
            "last_modified_utc": item["last_modified_utc"],
        }
        for item in objects
    ]
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(payload)


def load_inventory() -> dict[str, Any]:
    with gzip.open(SOURCE_INVENTORY_PATH, "rt", encoding="utf-8") as handle:
        inventory = json.load(handle)
    if inventory["schema"] != "task475-boreas-source-inventory/1":
        raise ValueError("unexpected source inventory schema")
    if inventory["object_count"] != 190_955:
        raise ValueError("source object-count drift")
    if inventory["total_bytes"] != 393_527_823_019:
        raise ValueError("source byte-count drift")
    if inventory["selection_identity_digest_sha256"] != SELECTION_IDENTITY_DIGEST:
        raise ValueError("source selection identity drift")
    observed = _semantic_inventory_digest(inventory["objects"])
    if observed != SOURCE_INVENTORY_DIGEST:
        raise ValueError("source inventory semantic digest drift")
    if inventory["inventory_digest_sha256"] != observed:
        raise ValueError("source inventory declared digest mismatch")
    if sha256_lf_text_file(CENSUS_PATH) != inventory["census_sha256"]:
        raise ValueError("frozen census file drift")
    keys = [item["key"] for item in inventory["objects"]]
    if keys != sorted(keys) or len(keys) != len(set(keys)):
        raise ValueError("source inventory keys must be sorted and unique")
    return inventory


def inventory_by_key(inventory: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["key"]: item for item in inventory["objects"]}


def unsigned_s3_client():
    return boto3.client(
        "s3",
        region_name=REGION,
        config=Config(
            signature_version=UNSIGNED,
            retries={"max_attempts": 10, "mode": "adaptive"},
            max_pool_connections=12,
        ),
    )


def cache_path(cache_root: Path, key: str) -> Path:
    return cache_root.joinpath(*key.split("/"))


def ensure_object(
    client,
    cache_root: Path,
    entry: dict[str, Any],
) -> dict[str, Any]:
    path = cache_path(cache_root, entry["key"])
    if path.exists():
        payload = path.read_bytes()
    else:
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = client.get_object(
                    Bucket=BUCKET,
                    Key=entry["key"],
                    IfMatch=entry["etag"],
                )
                payload = response["Body"].read()
                response_etag = response["ETag"].strip('"')
                response_modified = response["LastModified"].isoformat()
                if response_etag != entry["etag"]:
                    raise ValueError(f"ETag drift: {entry['key']}")
                if response_modified != entry["last_modified_utc"]:
                    raise ValueError(f"LastModified drift: {entry['key']}")
                break
            except Exception as error:  # bounded network retry
                last_error = error
                if attempt == 4:
                    raise
                time.sleep(0.5 * (attempt + 1))
        else:  # pragma: no cover
            raise RuntimeError("unreachable source download failure") from last_error
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        if temporary.exists():
            raise FileExistsError(f"source temporary path exists: {temporary}")
        temporary.write_bytes(payload)
        temporary.replace(path)
    if len(payload) != entry["bytes"]:
        raise ValueError(f"source byte-count drift: {entry['key']}")
    if "-" not in entry["etag"]:
        observed_md5 = hashlib.md5(payload, usedforsecurity=False).hexdigest()
        if observed_md5 != entry["etag"]:
            raise ValueError(f"source ETag/content drift: {entry['key']}")
    return {
        "key": entry["key"],
        "bytes": len(payload),
        "etag": entry["etag"],
        "last_modified_utc": entry["last_modified_utc"],
        "sha256": sha256_bytes(payload),
    }


def _pose_rows(path: Path) -> tuple[list[int], dict[int, list[str]], int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        rows = [row for row in reader if row]
    timestamps = [int(row[0]) for row in rows]
    if timestamps != sorted(timestamps):
        raise ValueError(f"pose timestamps must be nondecreasing: {path}")
    by_timestamp: dict[int, list[str]] = {}
    for row in rows:
        timestamp = int(row[0])
        if timestamp in by_timestamp and by_timestamp[timestamp] != row:
            raise ValueError(f"conflicting duplicate pose row: {path}: {timestamp}")
        by_timestamp[timestamp] = row
    unique = list(dict.fromkeys(timestamps))
    return unique, by_timestamp, len(timestamps) - len(unique)


def _nearest_earlier_on_tie(ordered: list[int], timestamp: int) -> int:
    index = bisect.bisect_left(ordered, timestamp)
    choices = []
    if index:
        choices.append(ordered[index - 1])
    if index < len(ordered):
        choices.append(ordered[index])
    if not choices:
        raise ValueError("camera timestamp inventory is empty")
    return min(choices, key=lambda item: (abs(item - timestamp), item))


def _accepted_windows(
    radar: list[int], camera: list[int]
) -> list[dict[str, Any]]:
    paired = [_nearest_earlier_on_tie(camera, timestamp) for timestamp in radar]
    deltas = [abs(left - right) for left, right in zip(radar, paired)]
    gaps = [right - left for left, right in pairwise(radar)]
    accepted = []
    for start in range(0, len(radar) - CLIP_LENGTH + 1, CLIP_LENGTH):
        stop = start + CLIP_LENGTH
        if any(delta > PAIR_THRESHOLD_US for delta in deltas[start:stop]):
            continue
        window_gaps = gaps[start : stop - 1]
        if any(
            abs(gap - RADAR_PERIOD_US) > RADAR_PERIOD_TOLERANCE_US
            for gap in window_gaps
        ):
            continue
        accepted.append(
            {
                "start_radar_timestamp_us": radar[start],
                "radar_timestamps_us": radar[start:stop],
                "camera_timestamps_us": paired[start:stop],
                "pair_abs_deltas_us": deltas[start:stop],
                "radar_gaps_us": window_gaps,
            }
        )
    return accepted


def _split(sequence_index: int) -> str:
    remainder = sequence_index % 10
    return "val" if remainder == 8 else "test" if remainder == 9 else "train"


def build_roster(
    cache_root: Path,
    inventory: dict[str, Any],
) -> tuple[list[Candidate], list[Candidate]]:
    """Return the 10K primary roster and 600 same-split frozen reserve."""
    entries = inventory_by_key(inventory)
    census = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
    sequences = [item["sequence"] for item in census["sequence_records"]]
    if sequences != sorted(sequences) or len(sequences) != 31:
        raise ValueError("frozen sequence census drift")
    client = unsigned_s3_client()
    windows_by_sequence: dict[str, list[dict[str, Any]]] = {}
    camera_rows_by_sequence: dict[str, dict[int, list[str]]] = {}
    split_by_sequence = {
        sequence: _split(index) for index, sequence in enumerate(sequences)
    }
    for sequence in sequences:
        camera_key = f"{sequence}/applanix/camera_poses.csv"
        radar_key = f"{sequence}/applanix/radar_poses.csv"
        for key in (camera_key, radar_key):
            if key not in entries:
                raise ValueError(f"support object missing from inventory: {key}")
            ensure_object(client, cache_root, entries[key])
        camera, camera_rows, camera_duplicates = _pose_rows(
            cache_path(cache_root, camera_key)
        )
        radar, _radar_rows, radar_duplicates = _pose_rows(
            cache_path(cache_root, radar_key)
        )
        expected_record = next(
            item for item in census["sequence_records"] if item["sequence"] == sequence
        )
        if camera_duplicates != expected_record["camera_exact_duplicate_pose_rows_removed"]:
            raise ValueError(f"camera duplicate-row census drift: {sequence}")
        if radar_duplicates != expected_record["radar_exact_duplicate_pose_rows_removed"]:
            raise ValueError(f"radar duplicate-row census drift: {sequence}")
        windows = _accepted_windows(radar, camera)
        expected_capacity = expected_record["strict_capacity"]
        if len(windows) != expected_capacity:
            raise ValueError(f"accepted-window census drift: {sequence}")
        windows_by_sequence[sequence] = windows
        camera_rows_by_sequence[sequence] = camera_rows

    digest_rows: list[dict[str, Any]] = []
    primary: list[Candidate] = []
    reserve: list[Candidate] = []
    for split in ("train", "val", "test"):
        split_sequences = [
            sequence for sequence in sequences if split_by_sequence[sequence] == split
        ]
        required = PRIMARY[split] + RESERVE[split]
        selected: list[tuple[str, int, dict[str, Any]]] = []
        round_index = 0
        while len(selected) < required:
            added = False
            for sequence in split_sequences:
                windows = windows_by_sequence[sequence]
                if round_index < len(windows):
                    selected.append((sequence, round_index, windows[round_index]))
                    added = True
                    if len(selected) == required:
                        break
            if not added:
                break
            round_index += 1
        if len(selected) != required:
            raise ValueError(f"split cannot satisfy primary plus reserve: {split}")
        for split_ordinal, (sequence, sequence_round, window) in enumerate(selected):
            is_reserve = split_ordinal >= PRIMARY[split]
            digest_rows.append(
                {
                    "split": split,
                    "ordinal": split_ordinal,
                    "reserve": is_reserve,
                    "sequence": sequence,
                    "start_radar_timestamp_us": window["start_radar_timestamp_us"],
                    "radar_timestamps_us": window["radar_timestamps_us"],
                    "camera_timestamps_us": window["camera_timestamps_us"],
                    "pair_abs_deltas_us": window["pair_abs_deltas_us"],
                }
            )
            speeds = []
            for timestamp in window["camera_timestamps_us"]:
                row = camera_rows_by_sequence[sequence][timestamp]
                speeds.append(
                    math.sqrt(sum(float(row[column]) ** 2 for column in (4, 5, 6)))
                )
            canonical_ordinal = (
                SPLIT_BASE[split] + split_ordinal if not is_reserve else -1
            )
            candidate = Candidate(
                canonical_ordinal=canonical_ordinal,
                split=split,
                split_ordinal=split_ordinal,
                reserve=is_reserve,
                sequence=sequence,
                sequence_window_round_index=sequence_round,
                start_radar_timestamp_us=window["start_radar_timestamp_us"],
                radar_timestamps_us=tuple(window["radar_timestamps_us"]),
                camera_timestamps_us=tuple(window["camera_timestamps_us"]),
                pair_abs_deltas_us=tuple(window["pair_abs_deltas_us"]),
                radar_gaps_us=tuple(window["radar_gaps_us"]),
                camera_pose_speed_mps=tuple(round(value, 6) for value in speeds),
            )
            (reserve if is_reserve else primary).append(candidate)

    digest = sha256_bytes(
        json.dumps(
            digest_rows,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )
    if digest != SELECTION_IDENTITY_DIGEST:
        raise ValueError("selected roster identity digest drift")
    primary.sort(key=lambda item: item.canonical_ordinal)
    if [item.canonical_ordinal for item in primary] != list(range(10_000)):
        raise ValueError("primary canonical ordinal continuity failure")
    return primary, reserve


def required_source_keys(candidate: Candidate) -> list[str]:
    sequence = candidate.sequence
    keys = []
    for camera_timestamp, radar_timestamp in zip(
        candidate.camera_timestamps_us, candidate.radar_timestamps_us
    ):
        keys.extend(
            (
                f"{sequence}/camera/{camera_timestamp}.png",
                f"{sequence}/radar/{radar_timestamp}.png",
            )
        )
    keys.extend(
        f"{sequence}/calib/{name}"
        for name in ("P_camera.txt", "T_camera_lidar.txt", "T_radar_lidar.txt")
    )
    return keys


def materialize_candidate(
    candidate: Candidate,
    cache_root: Path,
    inventory: dict[str, Any],
    client=None,
) -> dict[str, dict[str, Any]]:
    entries = inventory_by_key(inventory)
    client = client or unsigned_s3_client()
    records: dict[str, dict[str, Any]] = {}
    for key in required_source_keys(candidate):
        if key not in entries:
            raise ValueError(f"candidate source absent from frozen inventory: {key}")
        records[key] = ensure_object(client, cache_root, entries[key])
    calibration_payload = json.loads(
        CALIBRATION_HASHES_PATH.read_text(encoding="utf-8")
    )
    calibration_hashes = {
        item["key"]: item["sha256"] for item in calibration_payload["records"]
    }
    for name in ("P_camera.txt", "T_camera_lidar.txt", "T_radar_lidar.txt"):
        key = f"{candidate.sequence}/calib/{name}"
        if records[key]["sha256"] != calibration_hashes[key]:
            raise ValueError(f"calibration content hash drift: {key}")
    return records
