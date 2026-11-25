"""Canonical Metadata 1.2 validation plus atomic four-file publishing."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable

import cv2

METADATA_SCHEMA_CURRENT = "1.2"
EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(logical_identity).encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _require_keys(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical keys/order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str | None = None, expected_commit: str | None = None
) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical Metadata 1.2 top-level fields/order")
    if metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise ValueError("new formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")

    task = _require_keys(metadata["task"], ["id", "name", "modality"], "task")
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("metadata.task is invalid")
    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], "source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("pipeline source URI must use canonical Raw S3")

    media = _require_keys(metadata["media"], ["input", "target"], "media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(media[role], media_keys, f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        values = (item["width"], item["height"], item["fps"], item["num_frames"])
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError(f"metadata.media.{role} values must be numeric")
        if min(float(value) for value in values) <= 0:
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(
        metadata["pipeline"], ["name", "version", "commit"], "pipeline"
    )
    if not pipeline["name"] or not pipeline["version"] or not FULL_COMMIT.fullmatch(
        pipeline["commit"]
    ):
        raise ValueError("metadata.pipeline provenance is invalid")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("metadata.pipeline.commit does not match expected generation commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], "identity")
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    result = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(float(value) for value in result.values()) <= 0:
        raise ValueError(f"invalid video metadata: {path}: {result}")
    return result


def validate_sample(directory: Path, expected_commit: str | None = None) -> dict[str, Any]:
    files = {item.name for item in directory.iterdir() if not item.name.startswith(".")}
    if files != EXPECTED_FILES:
        raise ValueError(f"invalid four-file sample: {directory}: {sorted(files)}")
    if any((directory / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError(f"empty sample file: {directory}")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != prompt.strip() + "\n":
        raise ValueError("prompt must have one normalized trailing newline")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=directory.name, expected_commit=expected_commit)
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")
    return metadata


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
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def validate_metadata_set(paths: Iterable[str | Path], *, expected_commit: str) -> dict[str, Any]:
    commits: set[str] = set()
    count = 0
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit,
        )
        commits.add(metadata["pipeline"]["commit"])
        count += 1
    if count == 0 or commits != {expected_commit}:
        raise ValueError("metadata set is empty or contains mixed/false commits")
    return {
        "schema": "tv2v-metadata-audit/1",
        "metadata_count": count,
        "expected_commit": expected_commit,
        "observed_commits": sorted(commits),
        "valid": True,
    }
