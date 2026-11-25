"""Task-agnostic four-file and Metadata 1.2 validation helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg


EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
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


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(logical_identity)).hexdigest()


def _require_exact_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
    canonical_order: bool,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(f"metadata.{field} keys differ")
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
    canonical_order: bool = True,
) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must contain the canonical shared fields")
    if canonical_order and list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal output requires Metadata 1.2")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id differs from the sample directory")

    task = _require_exact_keys(
        metadata["task"],
        ["id", "name", "modality"],
        field="task",
        canonical_order=canonical_order,
    )
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty")

    source = _require_exact_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
        canonical_order=canonical_order,
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("real-data source URI must use s3://")

    media = _require_exact_keys(
        metadata["media"],
        ["input", "target"],
        field="media",
        canonical_order=canonical_order,
    )
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_exact_keys(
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

    pipeline = _require_exact_keys(
        metadata["pipeline"],
        ["name", "version", "commit"],
        field="pipeline",
        canonical_order=canonical_order,
    )
    if not all(
        isinstance(pipeline[key], str) and pipeline[key]
        for key in ("name", "version")
    ):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if not isinstance(pipeline["commit"], str) or not FULL_COMMIT.fullmatch(
        pipeline["commit"]
    ):
        raise ValueError("metadata.pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("metadata.pipeline.commit differs from producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_exact_keys(
        metadata["identity"],
        ["sample_fingerprint"],
        field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint differs from task/source/optional")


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


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    commit = subprocess.check_output(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def probe_video(path: Path, *, full_decode: bool = True) -> dict[str, Any]:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)]
    if full_decode:
        command.extend(
            [
                "-map",
                "0:v:0",
                "-progress",
                "pipe:1",
                "-nostats",
                "-f",
                "null",
                "-",
            ]
        )
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if full_decode and result.returncode != 0:
        raise ValueError(f"video decode failed: {path}")
    stream_lines = [line for line in result.stderr.splitlines() if "Video:" in line]
    if not stream_lines:
        raise ValueError(f"video stream is missing: {path}")
    stream = stream_lines[0]
    size_match = re.search(r"\b(\d{2,5})x(\d{2,5})\b", stream)
    fps_match = re.search(r"\b(\d+(?:\.\d+)?) fps\b", stream)
    codec_match = re.search(r"Video:\s*([^ ,]+)", stream)
    pixel_match = re.search(r"Video:[^,]+,\s*([^ (,]+)", stream)
    if not all((size_match, fps_match, codec_match, pixel_match)):
        raise ValueError(f"unable to parse video stream: {path}")
    frames: int | None = None
    if full_decode:
        observed = [int(value) for value in re.findall(r"(?m)^frame=(\d+)$", result.stdout)]
        if not observed:
            raise ValueError(f"decoded frame count is unavailable: {path}")
        frames = observed[-1]
    return {
        "file": path.name,
        "width": int(size_match.group(1)),
        "height": int(size_match.group(2)),
        "fps": float(fps_match.group(1)),
        "num_frames": frames,
        "codec": codec_match.group(1),
        "pixel_format": pixel_match.group(1),
    }


def validate_sample_directory(
    directory: Path,
    *,
    expected_commit: str,
    expected_prompt: str,
    expected_sample_id: str | None = None,
    full_decode: bool = True,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != EXPECTED_FILES:
        raise ValueError(f"four-file contract mismatch at {directory}: {sorted(names)}")
    if any((directory / name).stat().st_size <= 0 for name in EXPECTED_FILES):
        raise ValueError(f"empty canonical file at {directory}")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != expected_prompt.rstrip() + "\n":
        raise ValueError(f"exact Prompt differs at {directory}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
    )
    probes: dict[str, dict[str, Any]] = {}
    for role in ("input", "target"):
        probe = probe_video(directory / f"{role}_video.mp4", full_decode=full_decode)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "fps"):
            if probe[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata at {directory}")
        if full_decode and probe["num_frames"] != declared["num_frames"]:
            raise ValueError(f"{role} frame count differs at {directory}")
        probes[role] = probe
    for key in ("width", "height", "fps", "num_frames"):
        if metadata["media"]["input"][key] != metadata["media"]["target"][key]:
            raise ValueError(f"Input/Target {key} differs at {directory}")
    if (directory / "input_video.mp4").read_bytes() == (
        directory / "target_video.mp4"
    ).read_bytes():
        raise ValueError(f"Input and Target bytes are identical at {directory}")
    return {"metadata": metadata, "media": probes}
