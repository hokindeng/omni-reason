"""Canonical four-file, Metadata 1.2, and clean-worktree helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
FOUR_FILES = {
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


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return sha256_bytes(canonical_json(logical_identity).encode("utf-8"))


def _require_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(
            f"metadata.{field} must use exactly this order: {', '.join(keys)}"
        )
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level fields/order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("new formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")

    task = _require_keys(
        metadata["task"], ["id", "name", "modality"], field="task"
    )
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("metadata.task is invalid")

    source = _require_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source values must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    for role in ("input", "target"):
        item = _require_keys(
            media[role],
            ["file", "width", "height", "fps", "num_frames"],
            field=f"media.{role}",
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        if (
            not isinstance(item["width"], int)
            or not isinstance(item["height"], int)
            or not isinstance(item["num_frames"], int)
            or isinstance(item["fps"], bool)
            or not isinstance(item["fps"], (int, float))
            or min(
                item["width"],
                item["height"],
                item["num_frames"],
                float(item["fps"]),
            )
            <= 0
        ):
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(
        metadata["pipeline"],
        ["name", "version", "commit"],
        field="pipeline",
    )
    if not pipeline["name"] or not pipeline["version"]:
        raise ValueError("metadata.pipeline name/version must be non-empty")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("metadata.pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("metadata.pipeline.commit differs from producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"], ["sample_fingerprint"], field="identity"
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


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


def validate_sample_directory(
    sample_dir: str | Path,
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
    expected_prompt: str | None = None,
) -> dict[str, Any]:
    path = Path(sample_dir)
    if not path.is_dir():
        raise ValueError(f"sample directory does not exist: {path}")
    names = {item.name for item in path.iterdir()}
    if names != FOUR_FILES:
        raise ValueError(f"{path} does not contain exactly four canonical files")
    for name in FOUR_FILES:
        if (path / name).stat().st_size <= 0:
            raise ValueError(f"{path / name} is empty")
    if expected_prompt is not None:
        prompt = (path / "prompt.txt").read_text(encoding="utf-8")
        if prompt != expected_prompt:
            raise ValueError("Prompt bytes do not match task contract")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id or path.name,
        expected_commit=expected_commit,
    )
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
        raise ValueError("formal generation requires a clean worktree")


def resolve_commit(repository_root: str | Path, *, allow_dirty: bool) -> str:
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
