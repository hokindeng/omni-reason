"""Task-agnostic four-file and Metadata 1.2 helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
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


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def canonical_fingerprint(task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json({"task": task, "source": source, "optional": optional})).hexdigest()


def compute_sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    """Hash logical sample identity; pipeline provenance is intentionally excluded."""
    return canonical_fingerprint(metadata["task"], metadata["source"], metadata["optional"])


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
        raise ValueError(f"metadata.{field} must contain exactly {', '.join(keys)}")
    if canonical_order and list(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical order: {', '.join(keys)}")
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

    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task", canonical_order=canonical_order)
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")

    source = _require_keys(metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source", canonical_order=canonical_order)
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(metadata["media"], ["input", "target"], field="media", canonical_order=canonical_order)
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(media[role], media_keys, field=f"media.{role}", canonical_order=canonical_order)
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        numeric_values = (item["width"], item["height"], item["num_frames"], item["fps"])
        if (
            not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in numeric_values)
            or not all(float(value) > 0 for value in numeric_values)
            or not all(isinstance(item[key], int) for key in ("width", "height", "num_frames"))
        ):
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline_keys = ["name", "version", "commit"] if schema == METADATA_SCHEMA_CURRENT else ["name", "version"]
    pipeline = _require_keys(metadata["pipeline"], pipeline_keys, field="pipeline", canonical_order=canonical_order)
    if not all(isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if schema == METADATA_SCHEMA_CURRENT:
        commit = pipeline["commit"]
        if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
            raise ValueError("metadata.pipeline.commit must be a full lowercase 40-character SHA")
        if expected_commit is not None and commit != expected_commit:
            raise ValueError("metadata.pipeline.commit does not match the expected generation commit")
    elif expected_commit is not None:
        raise ValueError("Metadata 1.1 has no verifiable pipeline.commit")

    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], field="identity", canonical_order=canonical_order)
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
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


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name",
        "-of", "json", str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_frames") or stream.get("nb_read_frames")
    if not frames or frames == "N/A":
        frames = stream.get("nb_read_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"could not count frames: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(frames),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
    }


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    task: Mapping[str, Any]
    source: Mapping[str, Any]
    pipeline: Mapping[str, Any]
    optional: Mapping[str, Any]


def validate_sample(directory: Path, expected_commit: str | None = None, expected_sample_id: str | None = None) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    metadata = json.loads((directory / "metadata.json").read_text())
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    probes = {}
    for role, filename in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
        observed = probe_video(directory / filename)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if (directory / "input_video.mp4").read_bytes() == (directory / "target_video.mp4").read_bytes():
        raise ValueError("corrupted Input must differ from clean Target")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        fingerprint = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text() != sample.prompt.rstrip() + "\n":
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.rstrip() + "\n")
        input_media = probe_video(temporary / "input_video.mp4")
        target_media = probe_video(temporary / "target_video.mp4")
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2", "sample_id": sample.sample_id,
            "task": dict(sample.task), "source": dict(sample.source),
            "media": {
                "input": {key: input_media[key] for key in media_keys},
                "target": {key: target_media[key] for key in media_keys},
            },
            "pipeline": dict(sample.pipeline), "optional": dict(sample.optional),
            "identity": {"sample_fingerprint": canonical_fingerprint(sample.task, sample.source, sample.optional)},
        }
        (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
