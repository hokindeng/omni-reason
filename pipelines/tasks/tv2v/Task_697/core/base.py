"""Canonical Metadata 1.1 reader and Metadata 1.2 provenance validator."""

from __future__ import annotations

import hashlib
import shutil
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


class ValidationError(ValueError):
    """A sample violates the canonical Task 19 output contract."""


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
        raise ValidationError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValidationError(
            f"metadata.{field} must contain exactly {', '.join(keys)}"
        )
    if canonical_order and list(value) != keys:
        raise ValidationError(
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
        raise ValidationError("metadata must be an object")
    if set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValidationError("metadata must contain the canonical shared fields")
    if canonical_order and list(metadata) != TOP_LEVEL_ORDER:
        raise ValidationError("metadata must use canonical top-level order")

    schema = metadata["schema_version"]
    if schema not in {METADATA_SCHEMA_LEGACY, METADATA_SCHEMA_CURRENT}:
        raise ValidationError("metadata.schema_version must be 1.1 or 1.2")
    if require_1_2 and schema != METADATA_SCHEMA_CURRENT:
        raise ValidationError("new formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValidationError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValidationError("metadata.sample_id must be a non-empty string")

    task = _require_keys(
        metadata["task"],
        ["id", "name", "modality"],
        field="task",
        canonical_order=canonical_order,
    )
    if task["modality"] != "v2v":
        raise ValidationError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValidationError("metadata.task id/name must be non-empty strings")

    source = _require_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
        canonical_order=canonical_order,
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValidationError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValidationError("metadata.source.uri must use s3:// or generator://")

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
            raise ValidationError(f"metadata.media.{role}.file is not canonical")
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
            raise ValidationError(f"metadata.media.{role} values must be positive")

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
        raise ValidationError("metadata.pipeline name/version must be non-empty")
    if schema == METADATA_SCHEMA_CURRENT:
        commit = pipeline["commit"]
        if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
            raise ValidationError(
                "metadata.pipeline.commit must be a full lowercase 40-character SHA"
            )
        if expected_commit is not None and commit != expected_commit:
            raise ValidationError(
                "metadata.pipeline.commit does not match the expected generation commit"
            )
    elif expected_commit is not None:
        raise ValidationError("Metadata 1.1 has no verifiable pipeline.commit")

    if not isinstance(metadata["optional"], dict):
        raise ValidationError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"],
        ["sample_fingerprint"],
        field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValidationError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValidationError("sample_fingerprint does not match task/source/optional")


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
        raise ValidationError("formal Validation/Full Generation requires a clean worktree")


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
        raise ValidationError("git HEAD is not a full lowercase commit SHA")
    return commit


def validate_metadata_set(
    paths: Iterable[str | Path],
    *,
    expected_commit: str,
    require_1_2: bool = True,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(expected_commit):
        raise ValidationError("expected_commit must be a full lowercase commit SHA")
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
        raise ValidationError("metadata set is empty")
    if commits != {expected_commit}:
        raise ValidationError("metadata set contains mixed or false pipeline commits")
    return {
        "schema": "tv2v-metadata-audit/1",
        "metadata_count": count,
        "expected_commit": expected_commit,
        "observed_commits": sorted(commits),
        "valid": True,
    }

REQUIRED_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)


@dataclass(frozen=True)
class TaskSample:
    """One Task 19 V2V sample before it is materialized on disk."""

    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def validate_sample(
    task_dir: Path,
    *,
    exact: bool = True,
    expected_commit: str | None = None,
    require_1_2: bool = True,
) -> None:
    """Validate a strict four-file Task 19 sample and its Metadata 1.2 record."""
    task_dir = Path(task_dir)
    if not task_dir.is_dir():
        raise ValidationError(f"sample directory does not exist: {task_dir}")

    present = {path.name for path in task_dir.iterdir() if path.is_file()}
    missing = REQUIRED_FILES - present
    extras = present - REQUIRED_FILES
    if missing:
        raise ValidationError(f"{task_dir}: missing required files: {sorted(missing)}")
    if exact and extras:
        raise ValidationError(f"{task_dir}: unexpected files: {sorted(extras)}")

    for video_name in ("input_video.mp4", "target_video.mp4"):
        if (task_dir / video_name).stat().st_size == 0:
            raise ValidationError(f"{task_dir / video_name}: empty video")
    prompt = (task_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValidationError(f"{task_dir / 'prompt.txt'}: empty prompt")
    try:
        metadata = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{task_dir / 'metadata.json'}: invalid JSON") from exc
    if not isinstance(metadata, dict):
        raise ValidationError(f"{task_dir / 'metadata.json'}: must contain an object")
    validate_metadata(
        metadata,
        sample_id=task_dir.name,
        expected_commit=expected_commit,
        require_1_2=require_1_2,
    )


def write_sample(sample: TaskSample, output_dir: Path) -> Path:
    """Write a new sample directory and validate its strict four-file layout.

    Callers must provide a fresh directory. Refusing to overwrite is deliberate:
    official-data artifacts must be archived rather than silently replaced.
    """
    output_dir = Path(output_dir)
    if output_dir.name != sample.sample_id:
        raise ValidationError(
            f"output directory name {output_dir.name!r} does not match "
            f"sample_id {sample.sample_id!r}"
        )
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {output_dir}")
    output_dir.mkdir(parents=True)

    for source_path, destination_name in (
        (Path(sample.input_video), "input_video.mp4"),
        (Path(sample.target_video), "target_video.mp4"),
    ):
        if not source_path.is_file() or source_path.stat().st_size == 0:
            raise FileNotFoundError(f"staged video is missing or empty: {source_path}")
        shutil.copy2(source_path, output_dir / destination_name)

    (output_dir / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
    (output_dir / "metadata.json").write_text(
        json.dumps(dict(sample.metadata), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    validate_sample(output_dir, require_1_2=True)
    return output_dir
