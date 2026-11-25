"""Task-agnostic four-file and Metadata 1.2 helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

METADATA_SCHEMA_CURRENT = "1.2"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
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


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return sha256_bytes(canonical_json(logical_identity))


def _require_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(f"metadata.{field} must contain exactly {', '.join(keys)}")
    if list(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    if not isinstance(metadata, dict) or set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must contain the canonical shared fields")
    if list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")
    if metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise ValueError("formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")

    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")

    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(media[role], media_keys, field=f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        values = (item["width"], item["height"], item["num_frames"], item["fps"])
        if any(isinstance(value, bool) or not isinstance(value, int | float) for value in values):
            raise ValueError(f"metadata.media.{role} values must be numeric")
        if min(float(value) for value in values) <= 0:
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(metadata["pipeline"], ["name", "version", "commit"], field="pipeline")
    if not all(isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("metadata.pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("metadata.pipeline.commit does not match expected commit")

    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], field="identity")
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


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
        raise ValueError("formal Validation/Full generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path, *, allow_dirty: bool = False) -> str:
    if not allow_dirty:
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


def validate_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str,
    expected_prompt: str | None = None,
) -> dict[str, Any]:
    path = Path(sample_dir)
    if not path.is_dir():
        raise ValueError(f"sample directory does not exist: {path}")
    observed = {item.name for item in path.iterdir() if item.is_file()}
    if observed != CANONICAL_FILES:
        raise ValueError(f"sample must contain exactly four canonical files: {path}")
    for name in CANONICAL_FILES:
        item = path / name
        if not item.is_file() or item.is_symlink() or item.stat().st_size <= 0:
            raise ValueError(f"sample file must be a non-empty regular file: {item}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=path.name, expected_commit=expected_commit)
    if expected_prompt is not None:
        prompt = (path / "prompt.txt").read_text(encoding="utf-8")
        if prompt != expected_prompt:
            raise ValueError(f"prompt bytes do not match: {path}")
    return metadata


def atomic_publish(staging_dir: str | Path, destination: str | Path) -> None:
    staging = Path(staging_dir)
    target = Path(destination)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {target}")
    if not staging.is_dir():
        raise ValueError(f"staging directory does not exist: {staging}")
    staging.replace(target)
