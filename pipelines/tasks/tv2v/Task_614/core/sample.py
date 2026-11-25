"""Task-agnostic four-file and Metadata 1.2 helpers for Task 614."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
FULL_COMMIT = 40


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_fingerprint(
    task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]
) -> str:
    return hashlib.sha256(
        canonical_json({"task": task, "source": source, "optional": optional})
    ).hexdigest()


def _valid_commit(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == FULL_COMMIT
        and all(character in "0123456789abcdef" for character in value)
    )


def probe_video(path: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        frame_count = sum(1 for _ in reader)
    finally:
        reader.close()
    if frame_count <= 0:
        raise ValueError(f"could not decode frames: {path}")
    width, height = stream["size"]
    return {
        "file": path.name,
        "width": int(width),
        "height": int(height),
        "fps": float(stream["fps"]),
        "num_frames": frame_count,
        "codec": str(stream.get("codec", "")).split(" ", 1)[0],
        "pixel_format": str(stream.get("pix_fmt", "")).split("(", 1)[0],
    }


def assert_clean_worktree(repository_root: Path) -> None:
    result = subprocess.run(
        [
            "git", "-C", str(repository_root), "status", "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        raise ValueError("formal Validation/Full generation requires a clean worktree")


def resolve_clean_commit(repository_root: Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not _valid_commit(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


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
    directory = Path(directory)
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != CANONICAL_FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in CANONICAL_FILES):
        raise ValueError("required sample file is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    top_order = [
        "schema_version", "sample_id", "task", "source", "media", "pipeline",
        "optional", "identity",
    ]
    if list(metadata) != top_order or set(metadata) != set(top_order):
        raise ValueError("metadata top-level canonical fields/order mismatch")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal samples require Metadata 1.2")
    if metadata["sample_id"] != (expected_sample_id or directory.name):
        raise ValueError("metadata sample identity mismatch")
    if list(metadata["task"]) != ["id", "name", "modality"]:
        raise ValueError("metadata task canonical fields/order mismatch")
    if metadata["task"]["modality"] != "v2v":
        raise ValueError("Task 614 modality must be v2v")
    if list(metadata["source"]) != ["dataset", "split", "sample_id", "uri"]:
        raise ValueError("metadata source canonical fields/order mismatch")
    if not metadata["source"]["uri"].startswith("s3://"):
        raise ValueError("formal source URI must be canonical s3:// Raw identity")
    if list(metadata["pipeline"]) != ["name", "version", "commit"]:
        raise ValueError("metadata pipeline canonical fields/order mismatch")
    commit = metadata["pipeline"]["commit"]
    if not _valid_commit(commit):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")
    if list(metadata["identity"]) != ["sample_fingerprint"]:
        raise ValueError("metadata identity canonical fields/order mismatch")
    expected_fingerprint = canonical_fingerprint(
        metadata["task"], metadata["source"], metadata["optional"]
    )
    if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
        raise ValueError("sample fingerprint mismatch")
    probes: dict[str, dict[str, Any]] = {}
    for role in ("input", "target"):
        declared = metadata["media"][role]
        if list(declared) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(f"metadata media.{role} canonical fields/order mismatch")
        observed = probe_video(directory / f"{role}_video.mp4")
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-6:
            raise ValueError(f"{role} FPS differs from metadata")
        if not observed["codec"].startswith("h264") or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be H.264/yuv420p")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if probes["input"]["num_frames"] != 60 or probes["input"]["width"] != 512:
        raise ValueError("Task 614 media dimensions/frame count changed")
    if abs(probes["input"]["fps"] - 30.0) > 1e-6:
        raise ValueError("Task 614 media FPS changed")
    if sha256_file(directory / "input_video.mp4") == sha256_file(directory / "target_video.mp4"):
        raise ValueError("Input and Target videos must differ")
    expected_hashes = metadata["optional"].get("output_sha256")
    if expected_hashes != {
        "input_video.mp4": sha256_file(directory / "input_video.mp4"),
        "target_video.mp4": sha256_file(directory / "target_video.mp4"),
        "prompt.txt": sha256_file(directory / "prompt.txt"),
    }:
        raise ValueError("output SHA-256 values mismatch")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    output_root = Path(output_root)
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        expected = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != expected:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != sample.prompt:
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt, encoding="utf-8")
        input_media = probe_video(temporary / "input_video.mp4")
        target_media = probe_video(temporary / "target_video.mp4")
        media_keys = ("file", "width", "height", "fps", "num_frames")
        optional = dict(sample.optional)
        optional["output_sha256"] = {
            "input_video.mp4": sha256_file(temporary / "input_video.mp4"),
            "target_video.mp4": sha256_file(temporary / "target_video.mp4"),
            "prompt.txt": sha256_file(temporary / "prompt.txt"),
        }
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
            "optional": optional,
            "identity": {
                "sample_fingerprint": canonical_fingerprint(
                    sample.task, sample.source, optional
                )
            },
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
