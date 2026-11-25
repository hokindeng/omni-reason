"""Atomic RV2V sample writing and media validation for Task 341."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, sha256_file, validate_sample_directory


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name",
        "-of", "json", str(path),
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
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-map", "0:v:0", "-f", "null", "-"],
        check=True, capture_output=True,
    )
    frames = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "frame=best_effort_timestamp", "-of", "json", str(path)],
        text=True,
    )).get("frames", [])
    timestamps = [frame.get("best_effort_timestamp") for frame in frames]
    if len(timestamps) != expected_frames or any(value in {None, "N/A"} for value in timestamps):
        raise ValueError(f"decoded frame/PTS count mismatch: {path}")
    integers = [int(value) for value in timestamps]
    if any(right <= left for left, right in zip(integers, integers[1:])):
        raise ValueError(f"non-monotonic presentation timestamps: {path}")


def _media(path: Path, canonical_name: str) -> dict[str, Any]:
    observed = probe_video(path)
    if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
        raise ValueError(f"media must be H.264/yuv420p: {path}")
    return {
        "file": canonical_name,
        "width": observed["width"],
        "height": observed["height"],
        "fps": observed["fps"],
        "num_frames": observed["num_frames"],
    }


def build_metadata(root: Path, identity: dict[str, Any]) -> dict[str, Any]:
    reference_paths = sorted((root / "reference").glob("*.mp4"))
    if not reference_paths:
        raise ValueError("sample must contain at least one Reference video")
    reference_assets = []
    for reference_path in reference_paths:
        reference_media = probe_video(reference_path)
        reference_assets.append({
            "path": reference_path.relative_to(root).as_posix(),
            "mime_type": "video/mp4",
            "bytes": reference_path.stat().st_size,
            "sha256": sha256_file(reference_path),
            "properties": {
                "width": reference_media["width"],
                "height": reference_media["height"],
                "fps": reference_media["fps"],
                "num_frames": reference_media["num_frames"],
            },
        })
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": identity["sample_id"],
        "task": {
            "id": "Task_341",
            "name": "robot_command_state_tracking_error_visualization",
            "modality": "rv2v",
        },
        "source": identity["source"],
        "media": {
            "input": _media(root / "input_video.mp4", "input_video.mp4"),
            "target": _media(root / "target_video.mp4", "target_video.mp4"),
        },
        "reference": {
            "directory": "reference",
            "assets": reference_assets,
        },
        "pipeline": identity["pipeline"],
        "optional": identity["optional"],
        "identity": {"sample_fingerprint": ""},
    }
    metadata["optional"]["media_sha256"] = {
        "input": sha256_file(root / "input_video.mp4"),
        "target": sha256_file(root / "target_video.mp4"),
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def write_sample(
    output_root: Path, identity: dict[str, Any], prompt: str,
    render: Any,
) -> tuple[str, Path]:
    destination = output_root / identity["sample_id"]
    expected_prompt = prompt.rstrip() + "\n"
    if destination.exists():
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        validate_sample_directory(destination, expected_commit=identity["pipeline"]["commit"])
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError(f"existing Prompt collision: {destination.name}")
        if metadata["source"] != identity["source"]:
            raise ValueError(f"existing source collision: {destination.name}")
        frozen_optional = dict(identity["optional"])
        observed_optional = dict(metadata["optional"])
        for dynamic_key in ("media_sha256", "render_audit"):
            observed_optional.pop(dynamic_key, None)
            frozen_optional.pop(dynamic_key, None)
        if observed_optional != frozen_optional:
            raise ValueError(f"existing selection collision: {destination.name}")
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".staging-", dir=output_root))
    temporary = staging_root / identity["sample_id"]
    temporary.mkdir()
    try:
        (temporary / "reference").mkdir()
        render(temporary)
        (temporary / "prompt.txt").write_text(expected_prompt, encoding="utf-8")
        metadata = build_metadata(temporary, identity)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        validate_sample_directory(temporary, expected_commit=identity["pipeline"]["commit"])
        expected_frames = identity["optional"]["frame_count"]
        for path in (
            temporary / "input_video.mp4", temporary / "target_video.mp4",
            *sorted((temporary / "reference").glob("*.mp4")),
        ):
            verify_full_decode_and_pts(path, expected_frames)
        os.rename(temporary, destination)
        staging_root.rmdir()
        return "written", destination
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True,
    )
    if result.stdout:
        raise ValueError("formal generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    commit = subprocess.check_output(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"], text=True,
    ).strip()
    if not re_full_commit(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def re_full_commit(value: str) -> bool:
    return len(value) == 40 and all(character in "0123456789abcdef" for character in value)
