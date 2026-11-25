"""Metadata 1.2 construction and exact-four-file validation for Task 243."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import cv2

from src.generator.config import PIPELINE_NAME, PIPELINE_VERSION, PROMPT, TASK_ID, TASK_NAME


FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: dict[str, Any]) -> str:
    identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(identity).encode()).hexdigest()


def clean_commit(task_root: Path, requested: str | None = None) -> str:
    repository = subprocess.run(
        ["git", "-C", str(task_root), "rev-parse", "--show-toplevel"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", repository, "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    if status:
        raise RuntimeError("formal rendering requires a clean committed worktree")
    commit = subprocess.run(
        ["git", "-C", repository, "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    if requested is not None and requested != commit:
        raise ValueError("--pipeline-commit does not equal clean worktree HEAD")
    return commit


def build_metadata(
    *, sample_id: str, split: str, candidate_id: str, source_uri: str,
    input_probe: dict[str, Any], target_probe: dict[str, Any],
    pipeline_commit: str, optional: dict[str, Any],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": "Task243 procedural house layouts",
            "split": split,
            "sample_id": candidate_id,
            "uri": source_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_probe},
            "target": {"file": "target_video.mp4", **target_probe},
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def validate_metadata(metadata: dict[str, Any], *, sample_id: str, expected_commit: str | None) -> None:
    expected_top = ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]
    if list(metadata) != expected_top or set(metadata) != set(expected_top):
        raise ValueError("metadata must use canonical Metadata 1.2 top-level fields")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise ValueError("metadata schema/sample identity mismatch")
    if list(metadata["task"]) != ["id", "name", "modality"] or metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("metadata task identity mismatch")
    source = metadata["source"]
    if list(source) != ["dataset", "split", "sample_id", "uri"] or source["dataset"] != "Task243 procedural house layouts":
        raise ValueError("metadata source contract mismatch")
    match = re.fullmatch(r"candidate-(\d{9})", str(source["sample_id"]))
    if match is None or source["uri"] != f"generator://task-243/procedural-house-layout/{source['sample_id']}":
        raise ValueError("procedural candidate ID and generator URI disagree")
    candidate_index = int(match.group(1))
    if not 0 <= candidate_index < 3500:
        raise ValueError("procedural candidate index is out of range")
    expected_sample = f"Task_243_walkthrough_to_floorplan_reconstruction_{candidate_index + 1:09d}"
    if sample_id != expected_sample:
        raise ValueError("sample ID must map one-to-one from procedural candidate ID")
    expected_split = "train" if candidate_index < 3000 else "validation" if candidate_index < 3250 else "test"
    if source["split"] != expected_split:
        raise ValueError("source split disagrees with the fixed 3000/250/250 boundaries")
    for role in ("input", "target"):
        item = metadata["media"][role]
        if list(item) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(f"metadata media.{role} fields are not canonical")
        if item["file"] != f"{role}_video.mp4" or min(item["width"], item["height"], item["fps"], item["num_frames"]) <= 0:
            raise ValueError(f"invalid metadata media.{role}")
    if metadata["media"]["input"] != {"file": "input_video.mp4", **{k: metadata["media"]["target"][k] for k in ("width", "height", "fps", "num_frames")}}:
        raise ValueError("input and target media must be frame-aligned")
    pipeline = metadata["pipeline"]
    if list(pipeline) != ["name", "version", "commit"] or pipeline.get("name") != PIPELINE_NAME or pipeline.get("version") != PIPELINE_VERSION:
        raise ValueError("metadata pipeline identity mismatch")
    commit = pipeline.get("commit")
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("pipeline.commit must be a full lowercase commit")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("pipeline.commit differs from expected commit")
    optional = metadata["optional"]
    required_optional = {
        "candidate_index", "candidate_config_sha256", "renderer",
        "renderer_resolution", "fps", "path_policy", "observation_policy",
        "horizontal_fov_degrees", "room_count", "door_count", "window_count",
        "frame_count",
    }
    if not isinstance(optional, dict) or set(optional) != required_optional:
        raise ValueError("metadata optional fields do not match Task 243 identity contract")
    if optional["candidate_index"] != candidate_index or optional["frame_count"] != metadata["media"]["input"]["num_frames"]:
        raise ValueError("candidate/frame identity mismatch")
    if not isinstance(optional["candidate_config_sha256"], str) or not SHA256.fullmatch(optional["candidate_config_sha256"]):
        raise ValueError("candidate config digest is invalid")
    if optional["renderer"] != "deterministic-2.5d-cpu-raycaster" or optional["renderer_resolution"] != [640, 360]:
        raise ValueError("renderer identity mismatch")
    if optional["fps"] != 12 or optional["path_policy"] != "room-centroid-nearest-neighbor-a-star-100mm-grid" or optional["observation_policy"] != "cumulative-horizontal-field-of-view-until-first-wall":
        raise ValueError("renderer policy identity mismatch")
    if abs(float(optional["horizontal_fov_degrees"]) - 78.0) > 1e-6:
        raise ValueError("horizontal field of view identity mismatch")
    for field in ("room_count", "door_count", "window_count"):
        if not isinstance(optional[field], int) or optional[field] < 0:
            raise ValueError(f"{field} must be a non-negative integer")
    if optional["room_count"] < 1:
        raise ValueError("room_count must be positive")
    if list(metadata["identity"]) != ["sample_fingerprint"]:
        raise ValueError("metadata identity fields are not canonical")
    fingerprint = metadata["identity"].get("sample_fingerprint")
    if not isinstance(fingerprint, str) or not SHA256.fullmatch(fingerprint) or fingerprint != sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def probe_video(path: Path, ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    stream_text = result.stderr.lower()
    if not re.search(r"video:\s*h264\b", stream_text) or "yuv420p" not in stream_text:
        raise ValueError(f"video must be H.264 yuv420p: {path}")
    return {"width": width, "height": height, "fps": fps,
            "num_frames": num_frames, "codec_name": "h264", "pix_fmt": "yuv420p"}


def validate_visual_stream(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode video: {path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sorted({0, max(0, frame_count // 2), max(0, frame_count - 1)})
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            raise ValueError(f"cannot decode representative frame {index}: {path}")
        frames.append(frame)
    capture.release()
    if any(float(frame.std()) < 8.0 for frame in frames):
        raise ValueError(f"video contains a blank or near-uniform representative frame: {path}")


def validate_sample(sample_dir: Path, *, expected_commit: str | None = None, ffmpeg: str = "ffmpeg", probe_media: bool = True) -> dict[str, Any]:
    names = {item.name for item in sample_dir.iterdir()}
    if names != FILES:
        raise ValueError("Data Unit must contain exactly four canonical files")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sample_dir.name, expected_commit=expected_commit)
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if prompt != PROMPT + "\n":
        raise ValueError("prompt differs from the deterministic Task 243 prompt")
    if probe_media:
        actual_input = probe_video(sample_dir / "input_video.mp4", ffmpeg)
        actual_target = probe_video(sample_dir / "target_video.mp4", ffmpeg)
        declared_input = {k: metadata["media"]["input"][k] for k in ("width", "height", "fps", "num_frames")}
        declared_target = {k: metadata["media"]["target"][k] for k in ("width", "height", "fps", "num_frames")}
        if {k: actual_input[k] for k in declared_input} != declared_input:
            raise ValueError("input media probe mismatch")
        if {k: actual_target[k] for k in declared_target} != declared_target:
            raise ValueError("target media probe mismatch")
        for role, actual in (("input", actual_input), ("target", actual_target)):
            if actual["codec_name"] != "h264" or actual["pix_fmt"] != "yuv420p":
                raise ValueError(f"{role} must be H.264 yuv420p")
            validate_visual_stream(sample_dir / f"{role}_video.mp4")
    return {"sample_id": sample_dir.name, "fingerprint": metadata["identity"]["sample_fingerprint"], "valid": True}
