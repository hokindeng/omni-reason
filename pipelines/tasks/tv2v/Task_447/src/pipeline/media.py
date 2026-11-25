"""Task 447 media probing, hashing, and exact four-file checks."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from core import validate_metadata

FOUR_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec: str
    pixel_format: str
    size: int
    sha256: str

    def metadata(self, role: str) -> dict[str, Any]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    )


def probe_video(path: Path, *, full_decode: bool = True) -> VideoFacts:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,profile,pix_fmt,width,height,avg_frame_rate,nb_frames,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"{path} must expose exactly one selected video stream")
    stream = streams[0]
    frame_value = stream.get("nb_read_frames")
    if frame_value in {None, "N/A"}:
        counted = _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "json",
                str(path),
            ]
        )
        counted_streams = json.loads(counted.stdout).get("streams", [])
        if len(counted_streams) != 1:
            raise ValueError(f"could not count frames for {path}")
        frame_value = counted_streams[0].get("nb_read_frames")
    facts = VideoFacts(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=float(Fraction(stream["avg_frame_rate"])),
        num_frames=int(frame_value),
        duration_seconds=float(stream.get("duration", 0.0)),
        codec=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        size=path.stat().st_size,
        sha256=sha256_file(path),
    )
    if facts.codec != "h264" or facts.pixel_format != "yuv420p":
        raise ValueError(f"source media must be H.264/yuv420p: {path} {facts}")
    if stream.get("profile") not in {
        "Constrained Baseline",
        "Baseline",
        "Main",
        "High",
    }:
        raise ValueError(f"unsupported review codec profile: {stream.get('profile')}")
    if full_decode:
        _run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ]
        )
    return facts


def validate_pair(input_facts: VideoFacts, target_facts: VideoFacts) -> None:
    if (
        not math.isfinite(target_facts.fps)
        or target_facts.fps <= 0
        or not math.isclose(input_facts.fps, target_facts.fps, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("Input must match the positive native Target frame rate")
    if input_facts.num_frames != target_facts.num_frames or input_facts.num_frames < 2:
        raise ValueError(
            "paired frame counts must agree and contain motion-capable sequences"
        )
    if (
        abs(input_facts.duration_seconds - target_facts.duration_seconds)
        > 1 / target_facts.fps
    ):
        raise ValueError("canonical duration mismatch exceeds one frame")
    # Native geometry is independent: do not crop/stretch either stream.
    if input_facts.sha256 == target_facts.sha256:
        raise ValueError("Input and Target are unexpectedly byte-identical")


def validate_sample_directory(
    sample_dir: Path,
    *,
    expected_commit: str,
    expected_sample_id: str | None = None,
    expected_prompt: str | None = None,
    full_decode: bool = True,
) -> tuple[dict[str, Any], VideoFacts, VideoFacts]:
    if not sample_dir.is_dir() or {item.name for item in sample_dir.iterdir()} != set(
        FOUR_FILES
    ):
        raise ValueError(f"sample must contain exactly four files: {sample_dir}")
    if any((sample_dir / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"sample contains an empty file: {sample_dir}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.endswith("\n") or not prompt.strip():
        raise ValueError("Prompt must be one non-empty newline-terminated instruction")
    if expected_prompt is not None and prompt != expected_prompt + "\n":
        raise ValueError("Prompt differs from the selected publisher instruction")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    input_facts = probe_video(sample_dir / "input_video.mp4", full_decode=full_decode)
    target_facts = probe_video(sample_dir / "target_video.mp4", full_decode=full_decode)
    validate_pair(input_facts, target_facts)
    if input_facts.metadata("input") != metadata["media"]["input"]:
        raise ValueError("Input media facts differ from Metadata")
    if target_facts.metadata("target") != metadata["media"]["target"]:
        raise ValueError("Target media facts differ from Metadata")
    optional = metadata["optional"]
    if (
        optional.get("input_sha256") != input_facts.sha256
        or optional.get("target_sha256") != target_facts.sha256
    ):
        raise ValueError("media SHA-256 differs from Metadata")
    return metadata, input_facts, target_facts
