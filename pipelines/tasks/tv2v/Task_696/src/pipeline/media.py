from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .config import CODEC, CRF, HALF_WINDOW_FRAMES, PIXEL_FORMAT, PRESET


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps_numerator: int
    fps_denominator: int
    num_frames: int
    duration_seconds: float

    @property
    def fps(self) -> Fraction:
        return Fraction(self.fps_numerator, self.fps_denominator)

    def metadata(self, filename: str) -> dict:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "num_frames": self.num_frames,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> VideoProbe:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    payload = json.loads(result.stdout)
    stream = payload["streams"][0]
    num, den = (int(x) for x in stream["avg_frame_rate"].split("/"))
    duration = float(payload["format"]["duration"])
    frames = int(stream.get("nb_frames") or round(duration * num / den))
    return VideoProbe(
        width=int(stream["width"]), height=int(stream["height"]),
        fps_numerator=num, fps_denominator=den, num_frames=frames,
        duration_seconds=duration,
    )


def render_pair(source: Path, *, window_start_frame: int, fps: Fraction, input_path: Path, target_path: Path) -> None:
    if not source.is_file():
        raise ValueError(f"source video is missing: {source}")
    start_seconds = Fraction(window_start_frame, 1) / fps
    frame_count = HALF_WINDOW_FRAMES * 2
    graph = (
        f"[0:v:0]trim=start_frame=0:end_frame={frame_count},setpts=PTS-STARTPTS,split=2[a][b];"
        f"[a]trim=start_frame=0:end_frame={HALF_WINDOW_FRAMES},setpts=PTS-STARTPTS[in];"
        f"[b]trim=start_frame={HALF_WINDOW_FRAMES}:end_frame={frame_count},setpts=PTS-STARTPTS[tg]"
    )
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-ss", f"{float(start_seconds):.9f}",
        "-i", str(source), "-filter_complex", graph,
        "-map", "[in]", "-an", "-c:v", CODEC, "-crf", str(CRF),
        "-preset", PRESET, "-pix_fmt", PIXEL_FORMAT, "-threads", "1",
        "-movflags", "+faststart", str(input_path),
        "-map", "[tg]", "-an", "-c:v", CODEC, "-crf", str(CRF),
        "-preset", PRESET, "-pix_fmt", PIXEL_FORMAT, "-threads", "1",
        "-movflags", "+faststart", str(target_path),
    ]
    subprocess.run(cmd, check=True)


def validate_media(path: Path, *, expected_fps: Fraction) -> VideoProbe:
    probe = probe_video(path)
    if probe.num_frames != HALF_WINDOW_FRAMES:
        raise ValueError(f"expected {HALF_WINDOW_FRAMES} frames, observed {probe.num_frames}")
    if probe.fps != expected_fps:
        raise ValueError(f"expected fps {expected_fps}, observed {probe.fps}")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)
    return probe


def decode_yuv420p(path: Path, *, start_frame: int | None = None, fps: Fraction | None = None, frames: int | None = None) -> bytes:
    command = ["ffmpeg", "-v", "error"]
    if start_frame is not None:
        if fps is None:
            raise ValueError("fps is required with start_frame")
        command.extend(["-ss", f"{float(Fraction(start_frame, 1) / fps):.9f}"])
    command.extend(["-i", str(path), "-map", "0:v:0", "-an"])
    if frames is not None:
        command.extend(["-frames:v", str(frames)])
    command.extend(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    return subprocess.run(command, check=True, capture_output=True).stdout
