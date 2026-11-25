"""Deterministic video encoding and complete media validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import FPS, WINDOW_FRAMES

FOUR_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    sha256: str
    codec: str
    pixel_format: str

    def metadata(self, role: str) -> dict[str, object]:
        return {
            "file": f"{role}_video.mp4", "width": self.width, "height": self.height,
            "fps": self.fps, "num_frames": self.num_frames,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_jpegs(frames: Iterable[bytes], destination: Path) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "image2pipe", "-framerate", str(FPS), "-vcodec", "mjpeg", "-i", "pipe:0",
        "-frames:v", str(WINDOW_FRAMES), "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-vf", "scale=in_range=pc:out_range=tv,format=yuv420p",
        "-pix_fmt", "yuv420p", "-color_range", "tv", "-r", str(FPS),
        "-movflags", "+faststart", "-map_metadata", "-1", str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame)
        process.stdin.close()
        return_code = process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg encoding failed with exit code {return_code}")


def probe_video(path: Path, *, full_decode: bool = True) -> VideoFacts:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,codec_name,pix_fmt",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    stream = json.loads(output)["streams"][0]
    numerator, denominator = (int(part) for part in stream["avg_frame_rate"].split("/"))
    if full_decode:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    return VideoFacts(
        width=int(stream["width"]), height=int(stream["height"]),
        fps=numerator / denominator, num_frames=int(stream["nb_read_frames"]),
        sha256=sha256_file(path), codec=str(stream["codec_name"]),
        pixel_format=str(stream["pix_fmt"]),
    )


def validate_pair(input_facts: VideoFacts, target_facts: VideoFacts) -> None:
    for facts in (input_facts, target_facts):
        if facts.codec != "h264" or facts.pixel_format != "yuv420p":
            raise ValueError("video must be H.264/yuv420p")
        if facts.num_frames != WINDOW_FRAMES or abs(facts.fps - FPS) > 1e-6:
            raise ValueError("video timing differs from the Task contract")
    if (input_facts.width, input_facts.height, input_facts.fps, input_facts.num_frames) != (
        target_facts.width, target_facts.height, target_facts.fps, target_facts.num_frames
    ):
        raise ValueError("Input and Target media geometry/timing differ")
