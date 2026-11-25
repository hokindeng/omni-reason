"""Metadata 1.1 reader, Metadata 1.2 validator, and atomic sample writer."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

EXPECTED_FILES = {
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
METADATA_SCHEMA_LEGACY = "1.1"
METADATA_SCHEMA_CURRENT = "1.2"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    """Hash logical sample identity; pipeline provenance is intentionally excluded."""
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    payload = _canonical_json(logical_identity)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _require_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
    canonical_order: bool,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(
            f"metadata.{field} must contain exactly {', '.join(keys)}"
        )
    if canonical_order and list(value) != keys:
        raise ValueError(
            f"metadata.{field} must use canonical order: {', '.join(keys)}"
        )
    return value


def _fps(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def read_video_metadata(path: Path) -> dict[str, int | float]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    stream = streams[0]
    result = {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _fps(stream["r_frame_rate"]),
        "num_frames": int(stream["nb_frames"]),
    }
    if min(result.values()) <= 0:
        raise ValueError(f"Invalid video metadata: {path}: {result}")
    return result


def validate_metadata(
    metadata: dict[str, Any],
    sample_id: str | None = None,
    *,
    expected_commit: str | None = None,
    require_1_2: bool = False,
    canonical_order: bool = True,
) -> None:
    """Validate one Metadata 1.1 legacy input or formal Metadata 1.2 record."""
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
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
        raise ValueError("metadata.sample_id must equal the sample directory name")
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
    media_order = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(
            media[role],
            media_order,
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

    pipeline = metadata["pipeline"]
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
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"],
        ["sample_fingerprint"],
        field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("metadata identity fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("metadata identity fingerprint mismatch")


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(Path(repository_root)),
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
        ["git", "-C", str(Path(repository_root)), "rev-parse", "HEAD"],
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


def validate_sample(
    destination: Path,
    *,
    expected_commit: str | None = None,
    require_1_2: bool = True,
) -> None:
    destination = Path(destination)
    files = {
        path.name for path in destination.iterdir() if not path.name.startswith(".")
    }
    if files != EXPECTED_FILES:
        raise ValueError(f"Invalid four-file sample: {destination}: {sorted(files)}")
    if any((destination / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError(f"Empty sample file: {destination}")
    prompt = (destination / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip() or prompt != prompt.strip() + "\n":
        raise ValueError("prompt.txt must contain one normalized trailing newline")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        destination.name,
        expected_commit=expected_commit,
        require_1_2=require_1_2,
    )
    for role in ("input", "target"):
        observed = read_video_metadata(destination / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")


def write_sample(
    sample: TaskSample,
    output_root: Path,
    *,
    expected_commit: str,
) -> Path:
    output_root = Path(output_root)
    destination = output_root / sample.sample_id
    if destination.exists():
        validate_sample(destination, expected_commit=expected_commit)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root)
    )
    temporary = temporary_parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(
            sample.prompt.strip() + "\n",
            encoding="utf-8",
        )
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, expected_commit=expected_commit)
        temporary.rename(destination)
        temporary_parent.rmdir()
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return destination
