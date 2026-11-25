"""Canonical Metadata 1.1 reader and Metadata 1.2 provenance validator."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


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
SAMPLE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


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
        raise ValueError("metadata.optional must be an object")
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


def probe_video(path: str | Path) -> dict[str, int | float]:
    """Decode every frame and return the canonical media facts."""

    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open sample video: {path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (height, width, 3) or str(frame.dtype) != "uint8":
                raise ValueError(f"decoded sample frame has invalid geometry: {path}")
            frame_count += 1
    finally:
        capture.release()
    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise ValueError(f"sample video has invalid or empty media facts: {path}")
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frame_count,
    }


def validate_sample(
    path: str | Path,
    *,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    """Fully decode and validate one exact Task 316 four-file sample."""

    root = Path(path)
    if not root.is_dir() or {item.name for item in root.iterdir()} != SAMPLE_FILES:
        raise ValueError(f"sample must contain exactly four canonical files: {root}")
    for name in SAMPLE_FILES:
        if (root / name).stat().st_size <= 0:
            raise ValueError(f"empty sample file: {root / name}")
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.endswith("\n") or not prompt.strip():
        raise ValueError("prompt.txt must be non-empty UTF-8 with one trailing newline")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    observed_media = {}
    for role in ("input", "target"):
        observed = probe_video(root / f"{role}_video.mp4")
        expected = dict(metadata["media"][role])
        expected.pop("file")
        if observed["width"] != expected["width"] or observed["height"] != expected["height"]:
            raise ValueError(f"{role} dimensions disagree with metadata")
        if observed["num_frames"] != expected["num_frames"]:
            raise ValueError(f"{role} frame count disagrees with metadata")
        if abs(float(observed["fps"]) - float(expected["fps"])) > 1e-6:
            raise ValueError(f"{role} FPS disagrees with metadata")
        observed_media[role] = observed
    if observed_media["input"] != observed_media["target"]:
        raise ValueError("Task 316 Input and Target must be frame/geometry aligned")
    return metadata


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def write_sample(sample: TaskSample, output_root: str | Path) -> tuple[Path, bool]:
    """Validate then atomically publish a sample without replacing existing output."""

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / sample.sample_id
    expected_prompt = sample.prompt.rstrip("\n") + "\n"
    if destination.exists():
        existing = validate_sample(
            destination,
            expected_commit=sample.metadata["pipeline"]["commit"],
        )
        if existing != sample.metadata:
            raise RuntimeError(f"existing sample metadata collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise RuntimeError(f"existing sample Prompt collision: {sample.sample_id}")
        return destination, True
    temporary = root / f".{sample.sample_id}.tmp-{os.getpid()}"
    if temporary.exists():
        raise FileExistsError(f"temporary sample collision: {temporary}")
    temporary.mkdir()
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(expected_prompt, encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            expected_commit=sample.metadata["pipeline"]["commit"],
            expected_sample_id=sample.sample_id,
        )
        if destination.exists():
            raise FileExistsError(f"concurrent sample collision: {destination}")
        os.rename(temporary, destination)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return destination, False
