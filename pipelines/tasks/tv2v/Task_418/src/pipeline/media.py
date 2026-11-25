"""Task 418 MP4 probing and exact four-file validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from core import validate_metadata
from .config import FRAME_COUNT, OUTPUT_FPS, OUTPUT_SIZE, PROMPT


FOUR_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    codec_name: str
    pix_fmt: str
    sha256: str
    bytes: int

    def metadata(self, role: str) -> dict[str, Any]:
        return {
            "file": f"{role}_video.mp4", "width": self.width, "height": self.height,
            "fps": self.fps, "num_frames": self.num_frames,
        }


def probe_video(path: Path, *, full_decode: bool = True) -> VideoFacts:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    stream = json.loads(result.stdout)["streams"][0]
    facts = VideoFacts(
        width=int(stream["width"]), height=int(stream["height"]),
        fps=float(Fraction(stream["avg_frame_rate"])), num_frames=int(stream["nb_read_frames"]),
        codec_name=stream["codec_name"], pix_fmt=stream["pix_fmt"],
        sha256=sha256_file(path), bytes=path.stat().st_size,
    )
    if full_decode:
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "null", "-"], check=True)
    return facts


def validate_video(facts: VideoFacts) -> None:
    if (facts.width, facts.height, facts.num_frames) != (OUTPUT_SIZE, OUTPUT_SIZE, FRAME_COUNT):
        raise ValueError("video geometry/frame count differs from task contract")
    if abs(facts.fps - OUTPUT_FPS) > 1e-9:
        raise ValueError("video FPS differs from task contract")
    if facts.codec_name != "h264" or facts.pix_fmt != "yuv420p":
        raise ValueError("video must be H.264/yuv420p")


def validate_sample_directory(path: Path, *, expected_commit: str) -> tuple[dict[str, Any], VideoFacts, VideoFacts]:
    if {item.name for item in path.iterdir()} != set(FOUR_FILES):
        raise ValueError(f"sample does not contain exactly four files: {path.name}")
    if any((path / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError("sample contains an empty file")
    if (path / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt bytes differ from task contract")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=path.name, expected_commit=expected_commit, require_1_2=True)
    input_facts = probe_video(path / "input_video.mp4")
    target_facts = probe_video(path / "target_video.mp4")
    validate_video(input_facts)
    validate_video(target_facts)
    if metadata["media"]["input"] != input_facts.metadata("input") or metadata["media"]["target"] != target_facts.metadata("target"):
        raise ValueError("metadata media facts differ from payloads")
    if input_facts.sha256 == target_facts.sha256:
        raise ValueError("input and target videos are unexpectedly identical")
    return metadata, input_facts, target_facts
