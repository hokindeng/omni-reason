"""Canonical four-file TV2V sample contract."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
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
    "optional",
    "identity",
}
CANONICAL_TOP_LEVEL_KEYS = (
    "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity",
)
PUBLISH_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
METADATA_SCHEMA_LEGACY = "1.1"
METADATA_SCHEMA_CURRENT = "1.2"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")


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


def _require_exact_keys(
    value: Any,
    keys: tuple[str, ...],
    *,
    field: str,
    canonical_order: bool = True,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(f"metadata.{field} must contain exactly {', '.join(keys)}")
    if canonical_order and tuple(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any],
    sample_id: str | None = None,
    *,
    expected_commit: str | None = None,
    require_1_2: bool = False,
    canonical_order: bool = True,
) -> None:
    missing = REQUIRED_METADATA - metadata.keys()
    if missing:
        raise ValueError(f"Missing metadata fields: {sorted(missing)}")
    if set(metadata) != set(CANONICAL_TOP_LEVEL_KEYS):
        raise ValueError("metadata must contain the canonical shared fields")
    if canonical_order and tuple(metadata) != CANONICAL_TOP_LEVEL_KEYS:
        raise ValueError("metadata must use the canonical top-level key order")
    schema = metadata["schema_version"]
    if schema not in {METADATA_SCHEMA_LEGACY, METADATA_SCHEMA_CURRENT}:
        raise ValueError("metadata.schema_version must be 1.1 or 1.2")
    if require_1_2 and schema != METADATA_SCHEMA_CURRENT:
        raise ValueError("new formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must match the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")
    task = _require_exact_keys(
        metadata["task"], ("id", "name", "modality"), field="task",
        canonical_order=canonical_order,
    )
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")
    if task.get("modality") != "v2v":
        raise ValueError("metadata.task.modality must be 'v2v'")
    expected_prefix = f"{task['id']}_{task['name']}_"
    suffix = metadata["sample_id"].removeprefix(expected_prefix)
    if (
        not metadata["sample_id"].startswith(expected_prefix)
        or len(suffix) != 9
        or not suffix.isdigit()
    ):
        raise ValueError("sample_id must follow <ID>_<task_name>_NNNNNNNNN")
    source = _require_exact_keys(
        metadata["source"], ("dataset", "split", "sample_id", "uri"),
        field="source", canonical_order=canonical_order,
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    media_root = _require_exact_keys(
        metadata["media"], ("input", "target"), field="media",
        canonical_order=canonical_order,
    )
    for role in ("input", "target"):
        media = _require_exact_keys(
            media_root[role], ("file", "width", "height", "fps", "num_frames"),
            field=f"media.{role}", canonical_order=canonical_order,
        )
        if media["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is invalid")
        if (
            not isinstance(media["width"], int)
            or not isinstance(media["height"], int)
            or not isinstance(media["num_frames"], int)
            or isinstance(media["fps"], bool)
            or not isinstance(media["fps"], (int, float))
            or min(
                media["width"], media["height"], media["num_frames"], float(media["fps"])
            ) <= 0
        ):
            raise ValueError(f"metadata.media.{role} values must be positive")
    pipeline_keys = (
        ("name", "version", "commit")
        if schema == METADATA_SCHEMA_CURRENT
        else ("name", "version")
    )
    pipeline = _require_exact_keys(
        metadata["pipeline"], pipeline_keys, field="pipeline",
        canonical_order=canonical_order,
    )
    if not all(
        isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")
    ):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if schema == METADATA_SCHEMA_CURRENT:
        commit = pipeline["commit"]
        if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
            raise ValueError(
                "metadata.pipeline.commit must be a full lowercase 40-character SHA"
            )
        if expected_commit is not None and commit != expected_commit:
            raise ValueError(
                "metadata.pipeline.commit does not match the expected generation commit"
            )
    elif expected_commit is not None:
        raise ValueError("Metadata 1.1 has no verifiable pipeline.commit")
    identity = _require_exact_keys(
        metadata["identity"], ("sample_fingerprint",), field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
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


def validate_sample(
    sample_dir: Path,
    *,
    expected_commit: str | None = None,
    require_1_2: bool = False,
) -> None:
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
    validate_metadata(
        metadata,
        sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=require_1_2,
    )
    for role in ("input", "target"):
        observed = video_metadata(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(declared[key]) != observed[key]:
                raise ValueError(f"Declared {role} {key} does not match video")
        if abs(float(declared["fps"]) - observed["fps"]) > 0.01:
            raise ValueError(f"Declared {role} fps does not match video")


def publish_sample(
    sample_dir: Path,
    final_s3_uri: str,
    *,
    expected_commit: str,
    s3_client=None,
) -> str:
    """Validate, upload without overwrite, and verify one four-file sample."""
    sample_dir = Path(sample_dir)
    validate_sample(
        sample_dir,
        expected_commit=expected_commit,
        require_1_2=True,
    )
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


def sample_exists(
    sample_id: str,
    final_s3_uri: str,
    *,
    expected_commit: str,
    s3_client=None,
) -> bool:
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
    validate_metadata(
        metadata,
        sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    return True


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        raise ValueError("formal Validation/Full Generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def validate_metadata_set(
    paths: Iterable[str | Path],
    *,
    expected_commit: str,
) -> dict[str, Any]:
    commits: set[str] = set()
    count = 0
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit,
            require_1_2=True,
        )
        commits.add(metadata["pipeline"]["commit"])
        count += 1
    if count == 0:
        raise ValueError("metadata set is empty")
    if commits != {expected_commit}:
        raise ValueError("metadata set contains mixed or false pipeline commits")
    return {
        "schema": "tv2v-metadata-audit/1",
        "metadata_count": count,
        "expected_commit": expected_commit,
        "observed_commits": sorted(commits),
        "valid": True,
    }
