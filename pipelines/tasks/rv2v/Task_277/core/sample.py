"""Atomic RV2V sample construction for Task 277."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"could not count video frames: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(frames),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
    }


def verify_full_decode_and_pts(path: Path, expected_frames: int) -> None:
    """Fully decode one video and require strictly increasing presentation timestamps."""
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    payload = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )
    timestamps = [frame.get("best_effort_timestamp") for frame in payload.get("frames", [])]
    if len(timestamps) != expected_frames or any(value in {None, "N/A"} for value in timestamps):
        raise ValueError(f"decoded frame/PTS count mismatch: {path}")
    integer_timestamps = [int(value) for value in timestamps]
    if any(right <= left for left, right in itertools.pairwise(integer_timestamps)):
        raise ValueError(f"non-monotonic presentation timestamps: {path}")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    reference_video: Path
    prompt: str
    task: Mapping[str, Any]
    source: Mapping[str, Any]
    pipeline: Mapping[str, Any]
    optional: Mapping[str, Any]


def _media_metadata(path: Path, canonical_name: str) -> dict[str, Any]:
    observed = probe_video(path)
    return {
        "file": canonical_name,
        "width": observed["width"],
        "height": observed["height"],
        "fps": observed["fps"],
        "num_frames": observed["num_frames"],
    }


def build_metadata(sample: TaskSample, root: Path) -> dict[str, Any]:
    input_media = _media_metadata(root / "input_video.mp4", "input_video.mp4")
    target_media = _media_metadata(root / "target_video.mp4", "target_video.mp4")
    reference_path = root / "reference" / "preceding_rgb.mp4"
    reference_media = probe_video(reference_path)
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": sample.sample_id,
        "task": dict(sample.task),
        "source": dict(sample.source),
        "media": {"input": input_media, "target": target_media},
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": "reference/preceding_rgb.mp4",
                    "mime_type": "video/mp4",
                    "bytes": reference_path.stat().st_size,
                    "sha256": sha256_file(reference_path),
                    "properties": {
                        "width": reference_media["width"],
                        "height": reference_media["height"],
                        "fps": reference_media["fps"],
                        "num_frames": reference_media["num_frames"],
                    },
                }
            ],
        },
        "pipeline": dict(sample.pipeline),
        "optional": dict(sample.optional),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample.sample_id, expected_commit=str(sample.pipeline["commit"]))
    return metadata


def validate_existing_sample(
    root: Path,
    *,
    expected_commit: str,
    expected_sample_id: str,
) -> dict[str, Any]:
    validate_sample_directory(root, expected_commit=expected_commit)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["sample_id"] != expected_sample_id:
        raise ValueError("existing sample ID mismatch")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    expected_prompt = sample.prompt.rstrip() + "\n"
    if destination.exists():
        metadata = validate_existing_sample(
            destination,
            expected_commit=str(sample.pipeline["commit"]),
            expected_sample_id=sample.sample_id,
        )
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        generated_media = {
            "input": sample.input_video,
            "target": sample.target_video,
        }
        for role, path in generated_media.items():
            if sha256_file(path) != metadata["optional"]["media_sha256"][role]:
                raise ValueError(f"existing {role} collision: {sample.sample_id}")
        declared_reference = metadata["reference"]["assets"][0]
        if sha256_file(sample.reference_video) != declared_reference["sha256"]:
            raise ValueError(f"existing Reference collision: {sample.sample_id}")
        expected = build_metadata(sample, destination)
        if metadata["identity"]["sample_fingerprint"] != expected["identity"]["sample_fingerprint"]:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_root))
    temporary = staging_root / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(expected_prompt, encoding="utf-8")
        reference_root = temporary / "reference"
        reference_root.mkdir()
        shutil.copyfile(sample.reference_video, reference_root / "preceding_rgb.mp4")
        metadata = build_metadata(sample, temporary)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample_directory(temporary, expected_commit=str(sample.pipeline["commit"]))
        os.rename(temporary, destination)
        staging_root.rmdir()
        return "written", destination
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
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
        raise ValueError("formal generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    commit = subprocess.check_output(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit
