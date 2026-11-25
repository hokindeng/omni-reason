"""Single deterministic generation path for Gate B Validation and Full."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import cv2
from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET,
    FILES,
    FPS,
    HEIGHT,
    MAX_GPS_ERROR_SECONDS,
    NUM_FRAMES,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)
from .render import render_videos
from .selection import (
    Place,
    assigned_split,
    choose_options,
    haversine_km,
    select_frame_rows,
)

SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def load_catalog(
    catalog_path: Path, inventory_path: Path
) -> tuple[list[dict], dict[str, dict]]:
    catalog = _load_json(catalog_path)
    inventory = _load_json(inventory_path)
    if catalog.get("schema_version") != "task552-frodobots-candidate-catalog/2":
        raise ValueError("invalid Task_552 candidate catalog")
    if inventory.get("schema_version") != "task552-frodobots-raw-inventory/1":
        raise ValueError("invalid Task_552 Raw inventory")
    if inventory.get("raw_prefix") != RAW_PREFIX:
        raise ValueError("Raw inventory uses a noncanonical prefix")
    if not COMMIT.fullmatch(str(inventory.get("dataset_revision", ""))):
        raise ValueError("dataset_revision must be the pinned Hugging Face commit")
    if catalog.get("dataset_revision") != inventory["dataset_revision"]:
        raise ValueError("candidate catalog and Raw inventory pin different dataset revisions")
    shards: dict[str, dict] = {}
    for item in inventory.get("shards", []):
        name = item.get("name")
        if (
            not isinstance(name, str)
            or name in shards
            or item.get("s3_uri") != RAW_PREFIX + "shards/" + name
            or not item.get("version_id")
            or not SHA256.fullmatch(str(item.get("sha256", "")))
            or type(item.get("bytes")) is not int
            or item["bytes"] <= 0
        ):
            raise ValueError("invalid or duplicate Raw shard inventory row")
        shards[name] = item
    rows = catalog.get("candidates")
    places_raw = catalog.get("places")
    if not isinstance(rows, list) or not rows or not isinstance(places_raw, list):
        raise ValueError("candidate catalog must contain candidates and places")
    places = [Place(**item) for item in places_raw]
    if len({place.label for place in places}) != len(places):
        raise ValueError("place pool contains duplicate city/country labels")
    expected_keys = {
        "ride_id",
        "folder",
        "shard",
        "device_ref_id",
        "city",
        "country",
        "city_latitude",
        "city_longitude",
        "playlist_member",
        "timestamp_member",
        "gps_member",
        "window_start_time",
        "distractors",
    }
    seen_rides: set[str] = set()
    normalized: list[dict] = []
    for row in rows:
        if set(row) != expected_keys:
            raise ValueError("candidate row has unexpected fields")
        ride_id = str(row["ride_id"])
        if ride_id in seen_rides or row["shard"] not in shards:
            raise ValueError(
                "candidate ride is duplicate or lacks a retained Raw shard"
            )
        seen_rides.add(ride_id)
        folder = row["folder"].rstrip("/") + "/"
        for key in ("playlist_member", "timestamp_member", "gps_member"):
            if not row[key].startswith(folder) or ".." in PurePosixPath(row[key]).parts:
                raise ValueError("source member must remain inside its ride folder")
        correct = Place(
            row["city"],
            row["country"],
            float(row["city_latitude"]),
            float(row["city_longitude"]),
        )
        options, slot, option_roles = choose_options(
            correct, places, row["distractors"], ride_id
        )
        item = dict(row)
        item.update(
            {
                "ride_id": ride_id,
                "correct": correct,
                "options": options,
                "correct_index": slot,
                "option_roles": option_roles,
                "assigned_split": assigned_split(row["device_ref_id"]),
            }
        )
        normalized.append(item)
    return normalized, shards


def validate_gate_b_selection(rows: list[dict]) -> None:
    """The formal Gate B must exercise the fixed mixed-difficulty design."""
    if len(rows) != 8:
        raise ValueError("formal Gate B requires exactly eight distinct rides")
    if (
        len({row["ride_id"] for row in rows}) != 8
        or len({row["device_ref_id"] for row in rows}) != 8
    ):
        raise ValueError("formal Gate B requires eight rides from eight source groups")
    slots = [row["correct_index"] for row in rows]
    if any(slots.count(index) != 2 for index in range(4)):
        raise ValueError("formal Gate B requires each answer position exactly twice")
    if len({(row["city"], row["country"]) for row in rows}) < 8:
        raise ValueError("formal Gate B requires eight distinct correct city labels")
    expected_roles = {"correct", "near_same_country", "similar_foreign", "far_foreign"}
    for row in rows:
        if set(row["option_roles"]) != expected_roles:
            raise ValueError("every Gate B sample requires all four option roles")
        countries = {item.country for item in row["options"]}
        if len(countries) != 3:
            raise ValueError("mixed-difficulty options must span exactly three countries")


def archive_path(
    item: dict, cache_dir: Path, archive_dir: Path | None
) -> tuple[Path, bool]:
    name = item["name"]
    if archive_dir is not None and (archive_dir / name).is_file():
        path, downloaded = archive_dir / name, False
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path, downloaded = cache_dir / name, True
        if not path.exists():
            uri = urlparse(item["s3_uri"])
            subprocess.run(
                [
                    "aws",
                    "s3api",
                    "get-object",
                    "--bucket",
                    uri.netloc,
                    "--key",
                    uri.path.lstrip("/"),
                    "--version-id",
                    item["version_id"],
                    str(path),
                ],
                check=True,
            )
    if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
        raise ValueError(f"Raw shard checksum mismatch: {name}")
    return path, downloaded


def _extract_members(archive: Path, row: dict, destination: Path) -> dict[str, Path]:
    wanted = {
        row[key]: key for key in ("playlist_member", "timestamp_member", "gps_member")
    }
    with tarfile.open(archive, "r:") as source:
        members = {member.name: member for member in source.getmembers()}
        playlist = members.get(row["playlist_member"])
        if playlist is None or not playlist.isfile():
            raise ValueError("curated HLS playlist is missing from Raw shard")
        stream_prefix = str(PurePosixPath(playlist.name).parent) + "/"
        playlist_bytes = source.extractfile(playlist).read()
        segment_names = []
        for line in playlist_bytes.decode("utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                segment = PurePosixPath(stream_prefix + line)
                if segment.is_absolute() or ".." in segment.parts:
                    raise ValueError("HLS playlist contains an unsafe segment path")
                try:
                    segment.relative_to(PurePosixPath(row["folder"].rstrip("/")))
                except ValueError as error:
                    raise ValueError("HLS segment escapes the ride folder") from error
                segment_names.append(str(segment))
        for name in segment_names:
            wanted[name] = "segment"
        if not segment_names:
            raise ValueError("HLS playlist contains no media segments")
        extracted: dict[str, Path] = {}
        for name, role in wanted.items():
            member = members.get(name)
            if (
                member is None
                or not member.isfile()
                or ".." in PurePosixPath(name).parts
            ):
                raise ValueError(f"required safe tar member is missing: {name}")
            relative = PurePosixPath(name).relative_to(
                PurePosixPath(row["folder"].rstrip("/"))
            )
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if role != "segment":
                extracted[role] = target
    return extracted


def _read_timestamp_rows(path: Path) -> tuple[list[str], list[float]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"frame_id", "timestamp"}.issubset(rows[0]):
        raise ValueError("front-camera timestamp CSV lacks frame_id/timestamp")
    return [str(row["frame_id"]) for row in rows], [
        float(row["timestamp"]) for row in rows
    ]


def _read_gps(path: Path, midpoint: float) -> tuple[float, float, float]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    valid = []
    for row in rows:
        latitude, longitude = float(row["latitude"]), float(row["longitude"])
        if (
            (latitude, longitude) != (1000.0, 1000.0)
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            valid.append(
                (abs(float(row["timestamp"]) / 1000 - midpoint), latitude, longitude)
            )
    if not valid:
        raise ValueError("ride has no valid GPS fix")
    delta, latitude, longitude = min(valid)
    if delta > MAX_GPS_ERROR_SECONDS:
        raise ValueError("no GPS fix within two seconds of the clip midpoint")
    return latitude, longitude, delta


def _decode_selected(playlist: Path, selected_indices: list[int]) -> list:
    capture = cv2.VideoCapture(str(playlist))
    if not capture.isOpened():
        raise ValueError("cannot decode curated front-camera HLS playlist")
    wanted = set(selected_indices)
    frames = []
    index = 0
    last = selected_indices[-1]
    try:
        while index <= last:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"front-camera video ended before source frame {last}")
            if index in wanted:
                frames.append(frame.copy())
            index += 1
    finally:
        capture.release()
    if len(frames) != NUM_FRAMES:
        raise ValueError("decoder did not yield 80 distinct selected frames")
    return frames


def sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def metadata(
    row: dict,
    ordinal: int,
    commit: str,
    shard: dict,
    frame_ids: list[str],
    timestamps: list[float],
    gps: tuple[float, float, float],
) -> dict:
    sample = sample_id(ordinal)
    media = {
        role: {
            "file": f"{role}_video.mp4",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "num_frames": NUM_FRAMES,
        }
        for role in ("input", "target")
    }
    result = {
        "schema_version": "1.2",
        "sample_id": sample,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": row["assigned_split"],
            "sample_id": row["ride_id"],
            "uri": f"{shard['s3_uri']}?versionId={shard['version_id']}",
        },
        "media": media,
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "ride_id": row["ride_id"],
            "source_group": row["device_ref_id"],
            "source_folder": row["folder"],
            "source_shard": shard["name"],
            "source_sha256": shard["sha256"],
            "front_playlist_member": row["playlist_member"],
            "source_frame_ids": frame_ids,
            "source_frame_timestamps": [round(value, 6) for value in timestamps],
            "window_start_time": round(float(row["window_start_time"]), 6),
            "window_duration_seconds": 8.0,
            "city": row["city"],
            "country": row["country"],
            "gps_at_midpoint": {
                "latitude": gps[0],
                "longitude": gps[1],
                "time_delta_seconds": round(gps[2], 6),
            },
            "city_reference": {
                "latitude": row["city_latitude"],
                "longitude": row["city_longitude"],
            },
            "city_distance_km": round(
                haversine_km(
                    row["correct"], Place(row["city"], row["country"], gps[0], gps[1])
                ),
                3,
            ),
            "option_design": "mixed_difficulty",
            "options": [
                {"city": item.city, "country": item.country} for item in row["options"]
            ],
            "option_roles": row["option_roles"],
            "correct_option_index": row["correct_index"],
            "answer_encoding": "green_outline_added_to_preserved_input",
            "audio": False,
        },
        "identity": {"sample_fingerprint": ""},
    }
    result["identity"]["sample_fingerprint"] = compute_sample_fingerprint(result)
    validate_metadata(
        result, sample_id=sample, expected_commit=commit, require_1_2=True
    )
    return result


def _verify_package(path: Path, expected: dict) -> None:
    if (
        path.is_symlink()
        or not path.is_dir()
        or {item.name for item in path.iterdir()} != FILES
    ):
        raise ValueError("sample must contain exactly the canonical four files")
    if json.loads((path / "metadata.json").read_text(encoding="utf-8")) != expected:
        raise ValueError("existing metadata differs from current deterministic sample")
    if (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("sample prompt differs from the fixed contract")
    for role in ("input", "target"):
        capture = cv2.VideoCapture(str(path / f"{role}_video.mp4"))
        try:
            if (
                not capture.isOpened()
                or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != NUM_FRAMES
                or int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) != WIDTH
                or int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) != HEIGHT
                or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.01
            ):
                raise ValueError(f"invalid canonical {role} video")
        finally:
            capture.release()


def generate_one(
    row: dict,
    ordinal: int,
    shard: dict,
    archive: Path,
    output_root: Path,
    commit: str,
    resume: bool,
) -> tuple[str, str]:
    destination = output_root / sample_id(ordinal)
    with tempfile.TemporaryDirectory(prefix="task552-source-") as source_temp:
        extracted = _extract_members(archive, row, Path(source_temp))
        frame_ids_all, timestamps_all = _read_timestamp_rows(
            extracted["timestamp_member"]
        )
        selected = select_frame_rows(timestamps_all, float(row["window_start_time"]))
        frame_ids = [frame_ids_all[index] for index in selected]
        frame_times = [timestamps_all[index] for index in selected]
        midpoint = float(row["window_start_time"]) + 4.0
        gps = _read_gps(extracted["gps_member"], midpoint)
        distance = haversine_km(
            row["correct"], Place(row["city"], row["country"], gps[0], gps[1])
        )
        if distance > 75:
            raise ValueError(f"GPS/city label mismatch ({distance:.1f} km)")
        expected = metadata(row, ordinal, commit, shard, frame_ids, frame_times, gps)
        if destination.exists():
            if not resume:
                raise FileExistsError(f"refusing to overwrite {destination}")
            _verify_package(destination, expected)
            return destination.name, "resumed"
        frames = _decode_selected(extracted["playlist_member"], selected)
        staging = Path(
            tempfile.mkdtemp(prefix=destination.name + ".partial.", dir=output_root)
        )
        shutil.rmtree(staging)
        try:
            render_videos(frames, row["options"], row["correct_index"], staging)
            (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            (staging / "metadata.json").write_text(
                json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _verify_package(staging, expected)
            os.rename(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return destination.name, "generated"


def generate(
    *,
    catalog_path: Path,
    inventory_path: Path,
    output_root: Path,
    cache_dir: Path,
    archive_dir: Path | None,
    commit: str,
    gate_b: bool,
    first_n: int | None,
    resume: bool,
) -> dict:
    if not COMMIT.fullmatch(commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    rows, shards = load_catalog(catalog_path, inventory_path)
    if gate_b:
        validate_gate_b_selection(rows)
    if first_n is not None:
        if first_n <= 0 or first_n > len(rows):
            raise ValueError("first_n is outside the candidate catalog")
        rows = rows[:first_n]
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    by_shard: dict[str, list[tuple[int, dict]]] = {}
    for ordinal, row in enumerate(rows, 1):
        by_shard.setdefault(row["shard"], []).append((ordinal, row))
    for shard_name, group in by_shard.items():
        local, downloaded = archive_path(shards[shard_name], cache_dir, archive_dir)
        try:
            for ordinal, row in group:
                sample, disposition = generate_one(
                    row, ordinal, shards[shard_name], local, output_root, commit, resume
                )
                records.append({"sample_id": sample, "disposition": disposition})
        finally:
            if downloaded:
                local.unlink(missing_ok=True)
    return {"status": "PASS", "sample_count": len(records), "records": records}
