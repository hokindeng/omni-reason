"""Task 33 four-file helpers plus the vendored Metadata Contract 1.2 core.

The canonical metadata functions below are vendored from
``reference/metadata_contract/core/base.py``.  The small wrappers at the end
keep Task 33's existing four-file writer while requiring Metadata 1.2 for all
new packages.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

METADATA_SCHEMA_LEGACY = "1.1"
METADATA_SCHEMA_CURRENT = "1.2"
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
REQUIRED_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)


class ValidationError(ValueError):
    """Raised when a Task 33 sample violates its output contract."""


@dataclass(frozen=True)
class TaskSample:
    task_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    """Hash logical sample identity; pipeline provenance is intentionally excluded."""
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(
        _canonical_json(logical_identity).encode("utf-8")
    ).hexdigest()


def _require_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
    canonical_order: bool,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(
            f"metadata.{field} must contain exactly {', '.join(keys)}"
        )
    if canonical_order and list(value) != keys:
        raise ValueError(
            f"metadata.{field} must use canonical order: {', '.join(keys)}"
        )
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
    require_1_2: bool = False,
    canonical_order: bool = True,
) -> None:
    """Validate one Metadata 1.1 legacy input or formal Metadata 1.2 record."""
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be an object")
    if set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must contain the canonical shared fields")
    if canonical_order and list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")

    schema = metadata["schema_version"]
    if schema not in {METADATA_SCHEMA_LEGACY, METADATA_SCHEMA_CURRENT}:
        raise ValueError("metadata.schema_version must be 1.1 or 1.2")
    if require_1_2 and schema != METADATA_SCHEMA_CURRENT:
        raise ValueError("new formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")

    task = _require_keys(
        metadata["task"],
        ["id", "name", "modality"],
        field="task",
        canonical_order=canonical_order,
    )
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")

    source = _require_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
        canonical_order=canonical_order,
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(
        metadata["media"],
        ["input", "target"],
        field="media",
        canonical_order=canonical_order,
    )
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(
            media[role],
            media_keys,
            field=f"media.{role}",
            canonical_order=canonical_order,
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

    pipeline_keys = (
        ["name", "version", "commit"]
        if schema == METADATA_SCHEMA_CURRENT
        else ["name", "version"]
    )
    pipeline = _require_keys(
        metadata["pipeline"],
        pipeline_keys,
        field="pipeline",
        canonical_order=canonical_order,
    )
    if not all(
        isinstance(pipeline[key], str) and pipeline[key]
        for key in ("name", "version")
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

    if not isinstance(metadata["optional"], dict):
        raise TypeError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"],
        ["sample_fingerprint"],
        field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def assert_clean_worktree(repository_root: str | Path) -> None:
    root = Path(repository_root)
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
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
    require_1_2: bool = True,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(expected_commit):
        raise ValueError("expected_commit must be a full lowercase commit SHA")
    commits: set[str] = set()
    count = 0
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit,
            require_1_2=require_1_2,
        )
        if metadata["schema_version"] == METADATA_SCHEMA_CURRENT:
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


def sample_fingerprint(
    task: Mapping[str, Any],
    source: Mapping[str, Any],
    optional: Mapping[str, Any],
) -> str:
    """Compatibility wrapper for Task 33's writer call sites."""
    return compute_sample_fingerprint(
        {"task": dict(task), "source": dict(source), "optional": dict(optional)}
    )


def _raise_validation_error(action: str, exc: ValueError) -> None:
    raise ValidationError(f"{action}: {exc}") from exc


def validate_sample(
    sample_dir: Path,
    *,
    exact: bool = True,
    expected_sample_id: str | None = None,
    expected_commit: str | None = None,
    require_1_2: bool = True,
) -> dict[str, Any]:
    """Validate the exact four-file package and Task 33's Metadata 1.2 write profile."""
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise ValidationError(f"sample directory does not exist: {sample_dir}")
    files = {path.name for path in sample_dir.iterdir() if path.is_file()}
    missing, extras = REQUIRED_FILES - files, files - REQUIRED_FILES
    if missing:
        raise ValidationError(f"missing required files: {sorted(missing)}")
    if exact and extras:
        raise ValidationError(f"unexpected files: {sorted(extras)}")
    for name in ("input_video.mp4", "target_video.mp4"):
        if (sample_dir / name).stat().st_size == 0:
            raise ValidationError(f"empty video: {name}")
    if not (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip():
        raise ValidationError("prompt.txt is empty")
    try:
        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError("metadata.json is invalid JSON") from exc
    try:
        validate_metadata(
            metadata,
            sample_id=expected_sample_id or sample_dir.name,
            expected_commit=expected_commit,
            require_1_2=require_1_2,
        )
    except (TypeError, ValueError) as exc:
        _raise_validation_error("metadata contract failure", exc)
    return metadata


def write_sample(sample: TaskSample, output_dir: Path) -> Path:
    """Atomically publish one fresh Metadata 1.2 package without replacement."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {output_dir}")
    metadata = dict(sample.metadata)
    try:
        validate_metadata(
            metadata,
            sample_id=output_dir.name,
            require_1_2=True,
        )
    except (TypeError, ValueError) as exc:
        _raise_validation_error("metadata contract failure", exc)
    if metadata["task"]["id"] != sample.task_id:
        raise ValidationError("TaskSample.task_id does not match metadata.task.id")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = output_dir.parent / f".{output_dir.name}.publish-lock"
    try:
        lock_dir.mkdir()
    except FileExistsError:
        raise FileExistsError(
            f"sample publication is already locked: {output_dir}"
        ) from None
    staging_dir: Path | None = None
    try:
        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}-staging-", dir=output_dir.parent
            )
        )
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing sample: {output_dir}")
        for source, name in (
            (sample.input_video, "input_video.mp4"),
            (sample.target_video, "target_video.mp4"),
        ):
            source = Path(source)
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"staged media missing or empty: {source}")
            shutil.copy2(source, staging_dir / name)
        (staging_dir / "prompt.txt").write_text(
            sample.prompt.strip() + "\n", encoding="utf-8"
        )
        (staging_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            staging_dir,
            exact=True,
            expected_sample_id=output_dir.name,
            require_1_2=True,
        )
        if output_dir.exists():
            raise FileExistsError(
                f"refusing to overwrite concurrently created sample: {output_dir}"
            )
        os.rename(staging_dir, output_dir)
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir)
        lock_dir.rmdir()
    validate_sample(output_dir, exact=True, require_1_2=True)
    return output_dir
