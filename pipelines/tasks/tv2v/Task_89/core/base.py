"""Canonical four-file TV2V sample contract."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import cv2

REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
REQUIRED_METADATA = {
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "identity",
    "optional",
}
CANONICAL_TOP_LEVEL_KEYS = (
    "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity",
)
PUBLISH_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: dict[str, Any]


def video_metadata(path: Path) -> dict[str, int | float]:
    """Read intrinsic properties for one video without comparing it to another."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    result = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(result["width"], result["height"], result["num_frames"]) <= 0:
        raise ValueError(f"Invalid video stream: {path}")
    return result


def validate_metadata(metadata: dict[str, Any], sample_id: str) -> None:
    missing = REQUIRED_METADATA - metadata.keys()
    if missing:
        raise ValueError(f"Missing metadata fields: {sorted(missing)}")
    if tuple(metadata) != CANONICAL_TOP_LEVEL_KEYS:
        raise ValueError("metadata must use the canonical top-level key order")
    if metadata["schema_version"] not in {"1.1", "1.2"}:
        raise ValueError("metadata.schema_version must be '1.1' or '1.2'")
    if metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must match the sample directory")
    task = metadata["task"]
    if not isinstance(task, dict):
        raise ValueError("metadata.task must be an object")
    if metadata["schema_version"] == "1.2" and tuple(task) != ("id", "name", "modality"):
        raise ValueError("Metadata 1.2 task must use canonical key order")
    for key in ("id", "name", "modality"):
        if not task.get(key):
            raise ValueError(f"metadata.task.{key} is required")
    if task.get("modality") != "v2v":
        raise ValueError("metadata.task.modality must be 'v2v'")
    expected_prefix = f"{task['id']}_{task['name']}_"
    suffix = sample_id.removeprefix(expected_prefix)
    if not sample_id.startswith(expected_prefix) or len(suffix) != 9 or not suffix.isdigit():
        raise ValueError("sample_id must follow <ID>_<task_name>_NNNNNNNNN")
    source = metadata["source"]
    if not isinstance(source, dict):
        raise ValueError("metadata.source must be an object")
    if metadata["schema_version"] == "1.2" and tuple(source) != ("dataset", "split", "sample_id", "uri"):
        raise ValueError("Metadata 1.2 source must use canonical key order")
    for key in ("dataset", "split", "sample_id", "uri"):
        if not source.get(key):
            raise ValueError(f"metadata.source.{key} is required")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    if metadata["schema_version"] == "1.2" and tuple(metadata["media"]) != ("input", "target"):
        raise ValueError("Metadata 1.2 media must use canonical key order")
    for role in ("input", "target"):
        media = metadata["media"].get(role, {})
        if metadata["schema_version"] == "1.2" and tuple(media) != ("file", "width", "height", "fps", "num_frames"):
            raise ValueError(f"Metadata 1.2 media.{role} must use canonical key order")
        if media.get("file") != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is invalid")
        for key in ("width", "height", "fps", "num_frames"):
            if not media.get(key):
                raise ValueError(f"metadata.media.{role}.{key} is required")
    for key in ("name", "version"):
        if not metadata["pipeline"].get(key):
            raise ValueError(f"metadata.pipeline.{key} is required")
    if metadata["schema_version"] == "1.2":
        if tuple(metadata["pipeline"]) != ("name", "version", "commit"):
            raise ValueError("Metadata 1.2 pipeline must use canonical key order")
        commit = metadata["pipeline"].get("commit", "")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("metadata.pipeline.commit must be a full lowercase SHA")
    identity = metadata["identity"]
    if not isinstance(identity, dict):
        raise ValueError("metadata.identity must be an object")
    if metadata["schema_version"] == "1.2" and tuple(identity) != ("sample_fingerprint",):
        raise ValueError("Metadata 1.2 identity must use canonical key order")
    fingerprint = identity.get("sample_fingerprint", "")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("metadata.identity.sample_fingerprint must be a SHA-256 hex digest")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("metadata.identity.sample_fingerprint does not match sample identity")


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    """Hash stable logical sample identity using task, source, and optional facts."""
    identity_input = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata.get("optional", {}),
    }
    canonical = json.dumps(identity_input, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, text=True, capture_output=True,
    )
    if status.stdout:
        raise ValueError("formal Validation/Final generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True, text=True, capture_output=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("git HEAD is not a full lowercase SHA")
    return commit


def write_sample(sample: TaskSample, output_root: Path) -> Path:
    """Write one sample atomically enough for local generation."""
    destination = Path(output_root) / sample.sample_id
    destination.mkdir(parents=True, exist_ok=False)
    for source, filename in (
        (sample.input_video, "input_video.mp4"),
        (sample.target_video, "target_video.mp4"),
    ):
        shutil.move(str(source), destination / filename)
    (destination / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
    (destination / "metadata.json").write_text(
        json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    validate_sample(destination)
    return destination


def validate_sample(sample_dir: Path) -> None:
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise ValueError(f"Sample directory does not exist: {sample_dir}")
    actual = {path.name for path in sample_dir.iterdir() if not path.name.startswith(".")}
    if actual != REQUIRED_FILES:
        raise ValueError(f"Expected exactly {sorted(REQUIRED_FILES)}, found {sorted(actual)}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("prompt.txt must not be empty")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_dir.name)
    for role in ("input", "target"):
        observed = video_metadata(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(declared[key]) != observed[key]:
                raise ValueError(f"Declared {role} {key} does not match video")
        if abs(float(declared["fps"]) - observed["fps"]) > 0.01:
            raise ValueError(f"Declared {role} fps does not match video")


def publish_sample(sample_dir: Path, final_s3_uri: str, *, s3_client=None) -> str:
    """Validate, upload without overwrite, and verify one four-file sample."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    parsed = urlparse(final_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {final_s3_uri}")
    bucket = parsed.netloc
    sample_prefix = f"{parsed.path.strip('/')}/{sample_dir.name}"
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    existing = client.list_objects_v2(Bucket=bucket, Prefix=f"{sample_prefix}/", MaxKeys=1)
    if existing.get("KeyCount", 0):
        raise FileExistsError(f"Final sample already exists: s3://{bucket}/{sample_prefix}/")
    for filename in PUBLISH_FILES:
        client.upload_file(str(sample_dir / filename), bucket, f"{sample_prefix}/{filename}")
    for filename in PUBLISH_FILES:
        key = f"{sample_prefix}/{filename}"
        if client.head_object(Bucket=bucket, Key=key)["ContentLength"] <= 0:
            raise RuntimeError(f"Uploaded object is empty: s3://{bucket}/{key}")
    return f"s3://{bucket}/{sample_prefix}/"


def sample_exists(sample_id: str, final_s3_uri: str, *, s3_client=None) -> bool:
    """Return true only for a complete, non-empty, metadata-valid published sample."""
    parsed = urlparse(final_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {final_s3_uri}")
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    prefix = f"{parsed.path.strip('/')}/{sample_id}/"
    response = client.list_objects_v2(Bucket=parsed.netloc, Prefix=prefix)
    objects = {item["Key"].removeprefix(prefix): item["Size"] for item in response.get("Contents", [])}
    if not objects:
        return False
    if set(objects) != set(PUBLISH_FILES) or any(size <= 0 for size in objects.values()):
        raise ValueError(f"Existing Final sample is incomplete or invalid: s3://{parsed.netloc}/{prefix}")
    body = client.get_object(Bucket=parsed.netloc, Key=f"{prefix}metadata.json")["Body"].read()
    metadata = json.loads(body.decode("utf-8"))
    validate_metadata(metadata, sample_id)
    return True
