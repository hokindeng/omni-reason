"""Task 377 deterministic, create-only complete-episode materializer."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET,
    DATASET_REVISION,
    FPS,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    LEFT_STATE_INDEX,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RIGHT_STATE_INDEX,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    TASK_ID,
    TASK_NAME,
    VIEW,
    TRACE_MIN_RAD,
    TRACE_MAX_RAD,
    NEAR_STATIC_RANGE_RAD,
)
from .render import stream_render

FOUR_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract_input(candidate: dict, destination: Path) -> None:
    if candidate.get("input_video"):
        source = Path(candidate["input_video"])
        if not source.is_file():
            raise ValueError(f"missing input_video: {source}")
        if _sha256(source) != candidate["input_sha256"]:
            raise ValueError("input video SHA-256 does not match frozen Raw provenance")
        shutil.copyfile(source, destination)
        return
    source = candidate["video_source"]
    start = float(candidate["video_from_timestamp"])
    count = int(candidate["expected_frames"])
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", source,
        "-ss", f"{start:.9f}", "-frames:v", str(count), "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
        "-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1",
        "-movflags", "+faststart", str(destination),
    ]
    subprocess.run(command, check=True)


def _load_angles(candidate: dict) -> tuple[np.ndarray, np.ndarray]:
    data_path = Path(candidate["data_parquet"])
    if not data_path.is_file() or _sha256(data_path) != candidate["data_sha256"]:
        raise ValueError("data parquet SHA-256 does not match frozen Raw provenance")
    table = pq.read_table(
        data_path,
        columns=["observation.state", "observation.state_valid", "timestamp", "frame_index", "episode_index", "valid.frame"],
        filters=[("episode_index", "=", int(candidate["episode_index"]))],
    )
    rows = table.to_pylist()
    expected = int(candidate["expected_frames"])
    if len(rows) != expected:
        raise ValueError(f"episode data length mismatch: {len(rows)} != {expected}")
    if [int(row["frame_index"]) for row in rows] != list(range(expected)):
        raise ValueError("episode frame_index is not exact contiguous order")
    if not all(row["valid.frame"] for row in rows):
        raise ValueError("candidate contains invalid frames")
    state_valid = np.asarray([row["observation.state_valid"] for row in rows], dtype=bool)
    if state_valid.shape != (expected, 20) or not state_valid[:, [RIGHT_STATE_INDEX, LEFT_STATE_INDEX]].all():
        raise ValueError("candidate contains invalid current gripper state")
    state = np.asarray([row["observation.state"] for row in rows], dtype=np.float64)
    angles = state[:, [RIGHT_STATE_INDEX, LEFT_STATE_INDEX]]
    timestamps = np.asarray([row["timestamp"] for row in rows], dtype=np.float64)
    if state.shape != (expected, 20) or not np.isfinite(angles).all() or not np.isfinite(timestamps).all():
        raise ValueError("candidate state/timestamps are malformed")
    expected_timestamps = np.arange(expected, dtype=np.float64) / FPS
    if not np.allclose(timestamps, expected_timestamps, atol=2e-5, rtol=0):
        raise ValueError("state timestamps are not frame-aligned at 25 FPS")
    return angles, timestamps


def _existing(destination: Path, candidate: dict, commit: str) -> Path:
    if {item.name for item in destination.iterdir() if item.is_file()} != FOUR_FILES:
        raise ValueError(f"invalid existing four-file sample: {destination}")
    if any((destination / name).stat().st_size == 0 for name in FOUR_FILES):
        raise ValueError(f"empty existing file: {destination}")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=destination.name, expected_commit=commit, require_1_2=True)
    if metadata["source"] != {
        "dataset": DATASET,
        "split": candidate["split"],
        "sample_id": candidate["source_sample_id"],
        "uri": candidate["source_uri"],
    }:
        raise ValueError("existing sample source identity drift")
    if metadata["optional"]["raw_provenance"] != candidate["raw_provenance"]:
        raise ValueError("existing sample Raw provenance drift")
    if metadata["media"]["input"]["num_frames"] != int(candidate["expected_frames"]):
        raise ValueError("existing sample frame-count drift")
    if (destination / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("existing Prompt drift")
    return destination


def generate_candidate(candidate: dict, output_root: Path, commit: str) -> Path | None:
    if candidate.get("visibility_review") not in {"PASS", "OWNER_WAIVED"}:
        return None
    if candidate["visibility_review"] == "OWNER_WAIVED" and not candidate.get("owner_directive_sha256"):
        raise ValueError("Owner waiver requires immutable directive binding")
    if candidate.get("dataset_revision") != DATASET_REVISION or candidate.get("view") != VIEW:
        raise ValueError("candidate source revision/view drift")
    sample_id = candidate["sample_id"]
    destination = output_root / sample_id
    if destination.exists():
        return _existing(destination, candidate, commit)
    temporary = output_root / f".{sample_id}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir(parents=True)
    try:
        _extract_input(candidate, temporary / "input_video.mp4")
        expected = int(candidate["expected_frames"])
        angles, timestamps = _load_angles(candidate)
        stream_render(temporary / "input_video.mp4", temporary / "target_video.mp4", angles)
        (temporary / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
        optional = {
            "dataset_revision": DATASET_REVISION,
            "source_view": VIEW,
            "complete_natural_episode": True,
            "episode_index": int(candidate["episode_index"]),
            "task_text": candidate["task_text"],
            "frame_alignment": {"fps": FPS, "first_timestamp_s": float(timestamps[0]), "last_timestamp_s": float(timestamps[-1])},
            "state_labels": {
                "source": "observation.state",
                "right_dimension": RIGHT_STATE_INDEX,
                "left_dimension": LEFT_STATE_INDEX,
                "unit": "rad",
                "uses_action": False,
                "all_state_valid": True,
                "right_min_max": [float(angles[:, 0].min()), float(angles[:, 0].max())],
                "left_min_max": [float(angles[:, 1].min()), float(angles[:, 1].max())],
            },
            "trace_display": {
                "axis_rad": [TRACE_MIN_RAD, TRACE_MAX_RAD],
                "near_static_range_rad": NEAR_STATIC_RANGE_RAD,
                "pixel_reduction": "min-max-envelope",
                "near_static_channels": (np.ptp(angles, axis=0) <= NEAR_STATIC_RANGE_RAD).tolist(),
            },
            "visibility_review": {"status": candidate["visibility_review"], "record": candidate["visibility_record"], "visibility_verified": candidate["visibility_review"] == "PASS", "owner_directive_sha256": candidate.get("owner_directive_sha256")},
            "raw_provenance": candidate["raw_provenance"],
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {"dataset": DATASET, "split": candidate["split"], "sample_id": candidate["source_sample_id"], "uri": candidate["source_uri"]},
            "media": {
                "input": {"file": "input_video.mp4", "width": INPUT_WIDTH, "height": INPUT_HEIGHT, "fps": FPS, "num_frames": expected},
                "target": {"file": "target_video.mp4", "width": TARGET_WIDTH, "height": TARGET_HEIGHT, "fps": FPS, "num_frames": expected},
            },
            "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
        validate_metadata(metadata, sample_id=sample_id, expected_commit=commit, require_1_2=True)
        (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.rename(destination)
        return destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
