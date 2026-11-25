"""Media and exact four-file validation."""

from __future__ import annotations

import hashlib
import json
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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""): value.update(chunk)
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
        return {"file": f"{role}_video.mp4", "width": self.width, "height": self.height,
                "fps": self.fps, "num_frames": self.num_frames}


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")


def probe_video(path: Path, *, full_decode: bool = True) -> VideoFacts:
    result = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path)])
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1: raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    frame_value = stream.get("nb_frames")
    if frame_value in {None, "N/A"}:
        counted = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=nb_read_frames", "-of", "json", str(path)])
        frame_value = json.loads(counted.stdout)["streams"][0]["nb_read_frames"]
    facts = VideoFacts(int(stream["width"]), int(stream["height"]), float(Fraction(stream["avg_frame_rate"])),
        int(frame_value), float(stream.get("duration", 0.0)), str(stream.get("codec_name", "")),
        str(stream.get("pix_fmt", "")), path.stat().st_size, sha256_file(path))
    if facts.codec != "h264" or facts.pixel_format != "yuv420p":
        raise ValueError(f"source media must be H.264/yuv420p: {path}")
    if (facts.width, facts.height) not in {(1248, 720), (720, 1248)} or facts.fps != 10.0 or facts.num_frames != 81:
        raise ValueError(f"source media contract differs: {facts}")
    if full_decode: _run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"])
    return facts


def validate_pair(left: VideoFacts, right: VideoFacts) -> None:
    if (left.width, left.height, left.fps, left.num_frames) != (right.width, right.height, right.fps, right.num_frames):
        raise ValueError("Input/Target timing or geometry differs")
    if left.sha256 == right.sha256: raise ValueError("Input and Target are byte-identical")


def validate_sample_directory(sample_dir: Path, *, expected_commit: str,
                              expected_prompt: str | None = None, full_decode: bool = True):
    if not sample_dir.is_dir() or {item.name for item in sample_dir.iterdir()} != set(FOUR_FILES):
        raise ValueError(f"sample must contain exactly four files: {sample_dir}")
    if any((sample_dir / name).stat().st_size <= 0 for name in FOUR_FILES): raise ValueError("empty sample file")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.endswith("\n") or not prompt.strip(): raise ValueError("invalid prompt.txt")
    if expected_prompt is not None and prompt != expected_prompt + "\n": raise ValueError("prompt differs")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sample_dir.name, expected_commit=expected_commit, require_1_2=True)
    left, right = probe_video(sample_dir / "input_video.mp4", full_decode=full_decode), probe_video(sample_dir / "target_video.mp4", full_decode=full_decode)
    validate_pair(left, right)
    if left.metadata("input") != metadata["media"]["input"] or right.metadata("target") != metadata["media"]["target"]:
        raise ValueError("media facts differ from Metadata")
    if metadata["optional"].get("input_sha256") != left.sha256 or metadata["optional"].get("target_sha256") != right.sha256:
        raise ValueError("media hash differs from Metadata")
    return metadata, left, right
