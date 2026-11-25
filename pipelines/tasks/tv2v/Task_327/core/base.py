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
from typing import Any, Mapping

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TOP_LEVEL_ORDER = (
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
)
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_fingerprint(
    task: Mapping[str, Any],
    source: Mapping[str, Any],
    optional: Mapping[str, Any],
) -> str:
    return hashlib.sha256(
        canonical_json({"task": task, "source": source, "optional": optional})
    ).hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name",
        "-of",
        "json",
        str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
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


def _require_exact_keys(
    value: Any, keys: tuple[str, ...], *, field: str
) -> dict[str, Any]:
    if not isinstance(value, dict) or tuple(value) != keys:
        raise ValueError(f"metadata.{field} must use exact canonical keys {keys}")
    return value


def validate_metadata(
    metadata: dict[str, Any],
    sample_id: str,
    *,
    expected_commit: str | None = None,
) -> None:
    if tuple(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise ValueError("Metadata 1.2 sample identity mismatch")
    task = _require_exact_keys(
        metadata["task"], ("id", "name", "modality"), field="task"
    )
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("invalid task identity")
    prefix = f"{task['id']}_{task['name']}_"
    suffix = sample_id.removeprefix(prefix)
    if not sample_id.startswith(prefix) or len(suffix) != 9 or not suffix.isdigit():
        raise ValueError("sample_id must follow <ID>_<task_name>_NNNNNNNNN")
    source = _require_exact_keys(
        metadata["source"],
        ("dataset", "split", "sample_id", "uri"),
        field="source",
    )
    if not all(isinstance(item, str) and item for item in source.values()):
        raise ValueError("metadata.source values must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")
    media = _require_exact_keys(metadata["media"], ("input", "target"), field="media")
    media_keys = ("file", "width", "height", "fps", "num_frames")
    for role in ("input", "target"):
        item = _require_exact_keys(media[role], media_keys, field=f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        if (
            not isinstance(item["width"], int)
            or not isinstance(item["height"], int)
            or not isinstance(item["num_frames"], int)
            or isinstance(item["fps"], bool)
            or not isinstance(item["fps"], (int, float))
            or min(item["width"], item["height"], item["num_frames"], item["fps"]) <= 0
        ):
            raise ValueError(f"metadata.media.{role} values must be positive")
    pipeline = _require_exact_keys(
        metadata["pipeline"], ("name", "version", "commit"), field="pipeline"
    )
    if not pipeline["name"] or not pipeline["version"]:
        raise ValueError("pipeline name/version must be non-empty")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit and commit != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_exact_keys(
        metadata["identity"], ("sample_fingerprint",), field="identity"
    )
    expected = canonical_fingerprint(task, source, metadata["optional"])
    if identity["sample_fingerprint"] != expected:
        raise ValueError("sample fingerprint mismatch")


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


def validate_sample(
    directory: Path,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    if not directory.is_dir():
        raise ValueError(f"sample directory is missing: {directory}")
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip() or not prompt.endswith("\n"):
        raise ValueError("prompt.txt must contain one newline-terminated instruction")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        expected_sample_id or directory.name,
        expected_commit=expected_commit,
    )
    for role in ("input", "target"):
        observed = probe_video(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} fps differs from metadata")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    fingerprint = canonical_fingerprint(sample.task, sample.source, sample.optional)
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        if metadata["identity"]["sample_fingerprint"] != fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(
            encoding="utf-8"
        ) != sample.prompt.rstrip() + "\n":
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(
            sample.prompt.rstrip() + "\n", encoding="utf-8"
        )
        input_media = probe_video(temporary / "input_video.mp4")
        target_media = probe_video(temporary / "target_video.mp4")
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample.sample_id,
            "task": dict(sample.task),
            "source": dict(sample.source),
            "media": {
                "input": {key: input_media[key] for key in media_keys},
                "target": {key: target_media[key] for key in media_keys},
            },
            "pipeline": dict(sample.pipeline),
            "optional": dict(sample.optional),
            "identity": {"sample_fingerprint": fingerprint},
        }
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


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
    commit = subprocess.check_output(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit
