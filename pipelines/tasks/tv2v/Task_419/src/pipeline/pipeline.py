"""Generate four-file Task 419 samples from the frozen MRMS packet."""

from __future__ import annotations

import hashlib
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    FPS,
    INPUT_FRAMES,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SOURCE_BUCKET,
    TASK,
    TARGET_FRAMES,
)
from .render import encode, probe, render
from .source import decode_crop, load_source_packet, raw_path, sha256_file, verify_raw_packet


FOUR_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sample_id(ordinal: int) -> str:
    if ordinal < 0:
        raise ValueError("ordinal must be non-negative")
    return f"Task_419_mrms_radar_precipitation_nowcasting_{ordinal:09d}"


def split_for_window(window: dict[str, Any]) -> str:
    year = int(window["first_timestamp_utc"][:4])
    if year <= 2022:
        return "train"
    if year == 2023:
        return "validation"
    return "test"


def _media_metadata(path: Path) -> dict[str, Any]:
    facts = probe(path)
    return {key: facts[key] for key in ("file", "width", "height", "fps", "num_frames")}


def _validate_four_file_sample(path: Path, commit: str, identifier: str) -> dict[str, Any]:
    if not path.is_dir():
        raise ValueError(f"sample directory missing: {path}")
    names = {item.name for item in path.iterdir() if item.is_file()}
    if names != set(FOUR_FILES):
        raise ValueError(f"four-file contract mismatch: {identifier}: {sorted(names)}")
    if any((path / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"empty required file: {identifier}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=identifier,
        expected_commit=commit,
        require_1_2=True,
    )
    for role in ("input", "target"):
        facts = _media_metadata(path / f"{role}_video.mp4")
        if facts != metadata["media"][role]:
            raise ValueError(f"{role} media differs from metadata: {identifier}")
    if (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError(f"Prompt bytes differ: {identifier}")
    if (path / "input_video.mp4").read_bytes() == (path / "target_video.mp4").read_bytes():
        raise ValueError(f"Input and Target are byte-identical: {identifier}")
    return metadata


def _source_objects(
    objects: list[dict[str, Any]],
    raw_by_key: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    return [
        {
            "key": obj["key"],
            "timestamp_utc": obj["timestamp_utc"],
            "etag_md5": obj["etag_md5"],
            "compressed_sha256": raw_by_key[obj["key"]]["compressed_sha256"],
        }
        for obj in objects
    ]


def _build_expected_sample(
    temporary: Path,
    window: dict[str, Any],
    raw_by_key: dict[str, dict[str, Any]],
    raw_root: Path,
    commit: str,
    ordinal: int,
) -> dict[str, Any]:
    identifier = sample_id(ordinal)
    frames: dict[str, list[np.ndarray]] = {"input": [], "target": []}
    geometry: dict[str, Any] | None = None
    wet_fractions: list[float] = []
    numeric: list[np.ndarray] = []
    for obj in window["objects"]:
        path = raw_path(raw_root, obj)
        values, missing, current_geometry = decode_crop(
            path, window["crop_lonlat"], obj["timestamp_utc"]
        )
        if geometry is None:
            geometry = current_geometry
        elif geometry != current_geometry:
            raise ValueError(f"crop geometry changed within {window['window_id']}")
        valid = ~missing
        wet_fractions.append(float(np.mean((values >= 5.0) & valid)))
        numeric.append(values)
        frames[obj["role"]].append(render(values, missing))
    if len(frames["input"]) != INPUT_FRAMES or len(frames["target"]) != TARGET_FRAMES:
        raise ValueError(f"Input/Target frame count mismatch: {window['window_id']}")
    changes = []
    for left, right in zip(numeric, numeric[1:]):
        valid = (left > -90.0) & (right > -90.0)
        changes.append(float(np.mean(np.abs(right[valid] - left[valid]))) if np.any(valid) else 0.0)
    if max(wet_fractions) < 0.005 or max(changes) <= 0.0:
        raise ValueError(f"insufficient radar signal or temporal evolution: {window['window_id']}")

    input_path = temporary / "input_video.mp4"
    target_path = temporary / "target_video.mp4"
    encode(frames["input"], input_path)
    encode(frames["target"], target_path)
    (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
    objects = window["objects"]
    deltas = [
        int(
            (
                dt.datetime.fromisoformat(right["timestamp_utc"].replace("Z", "+00:00"))
                - dt.datetime.fromisoformat(left["timestamp_utc"].replace("Z", "+00:00"))
            ).total_seconds()
        )
        for left, right in zip(objects, objects[1:])
    ]
    optional = {
        "window_id": window["window_id"],
        "candidate_regime": window["candidate_regime"],
        "crop_lonlat": window["crop_lonlat"],
        "input_time_range_utc": [objects[0]["timestamp_utc"], objects[23]["timestamp_utc"]],
        "target_time_range_utc": [objects[24]["timestamp_utc"], objects[47]["timestamp_utc"]],
        "adjacent_cadence_seconds": deltas,
        "input_source_objects": _source_objects(objects[:24], raw_by_key),
        "target_source_objects": _source_objects(objects[24:], raw_by_key),
        "crop_grid_indices_inclusive": {
            key: geometry[key] for key in ("row0", "row1", "col0", "col1")
        },
    }
    metadata = {
        "schema_version": "1.2",
        "sample_id": identifier,
        "task": dict(TASK),
        "source": {
            "dataset": DATASET_NAME,
            "split": split_for_window(window),
            "sample_id": window["window_id"],
            "uri": f"s3://{SOURCE_BUCKET}/{objects[0]['key']}",
        },
        "media": {
            "input": _media_metadata(input_path),
            "target": _media_metadata(target_path),
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    (temporary / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _validate_four_file_sample(temporary, commit, identifier)
    return metadata


def _same_bytes(left: Path, right: Path) -> bool:
    return left.stat().st_size == right.stat().st_size and sha256_file(left) == sha256_file(right)


def _publish_or_resume(temporary: Path, destination: Path, commit: str, identifier: str) -> str:
    if destination.exists():
        _validate_four_file_sample(destination, commit, identifier)
        if any(not _same_bytes(temporary / name, destination / name) for name in FOUR_FILES):
            raise ValueError(f"existing sample is not an exact deterministic resume hit: {identifier}")
        return "skipped"
    try:
        os.mkdir(destination, 0o755)
    except FileExistsError as exc:
        raise ValueError(f"create-only sample destination appeared: {identifier}") from exc
    try:
        for name in FOUR_FILES:
            os.link(temporary / name, destination / name)
    except Exception:
        raise ValueError(f"partial create-only sample left for inspection: {destination}")
    _validate_four_file_sample(destination, commit, identifier)
    return "written"


def generate(
    source_lock: Path,
    confirmation: Path,
    raw_manifest: Path,
    raw_root: Path,
    output_root: Path,
    commit: str,
    *,
    num_samples: int | None = None,
    audit_output: Path | None = None,
) -> dict[str, Any]:
    windows, raw_by_key = load_source_packet(source_lock, confirmation, raw_manifest)
    raw_audit = verify_raw_packet(windows, raw_by_key, raw_root)
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        windows = windows[:num_samples]
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    processed = 0
    skipped = 0
    for ordinal, window in enumerate(windows):
        identifier = sample_id(ordinal)
        temporary = Path(tempfile.mkdtemp(prefix=f".{identifier}.", dir=output_root))
        try:
            metadata = _build_expected_sample(
                temporary, window, raw_by_key, raw_root, commit, ordinal
            )
            status = _publish_or_resume(temporary, output_root / identifier, commit, identifier)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        processed += status == "written"
        skipped += status == "skipped"
        destination = output_root / identifier
        records.append(
            {
                "sample_id": identifier,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "window_id": window["window_id"],
                "split": metadata["source"]["split"],
                "input_video_sha256": sha256_file(destination / "input_video.mp4"),
                "target_video_sha256": sha256_file(destination / "target_video.mp4"),
                "prompt_sha256": sha256_file(destination / "prompt.txt"),
                "metadata_sha256": sha256_file(destination / "metadata.json"),
                "status": status,
            }
        )
    result = {
        "schema": "task419-mrms-generation-audit/1",
        "pipeline_commit": commit,
        "source_lock_sha256": sha256_file(source_lock),
        "confirmation_sha256": sha256_file(confirmation),
        "raw_manifest_sha256": sha256_file(raw_manifest),
        "raw_preflight": raw_audit,
        "candidate_count": len(windows),
        "processed": processed,
        "skipped": skipped,
        "failed": 0,
        "samples": records,
    }
    if len({row["sample_fingerprint"] for row in records}) != len(records):
        raise ValueError("duplicate logical sample fingerprint")
    if audit_output is not None:
        content = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8")
        descriptor = os.open(audit_output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
    return result
