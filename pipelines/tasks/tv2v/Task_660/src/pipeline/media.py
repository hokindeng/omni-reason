from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .config import FPS, HEIGHT, WIDTH


@dataclass(frozen=True)
class VideoAudit:
    codec: str
    pixel_format: str
    width: int
    height: int
    fps: float
    num_frames: int
    has_audio: bool

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairAudit:
    input: VideoAudit
    target: VideoAudit

    def as_dict(self) -> dict[str, object]:
        return {"input": self.input.as_dict(), "target": self.target.as_dict()}


class RawVideoEncoder:
    def __init__(
        self,
        path: Path,
        *,
        ffmpeg: str,
        crf: int,
        num_frames: int,
    ) -> None:
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(int(FPS)),
            "-i",
            "pipe:0",
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-g",
            "60",
            "-keyint_min",
            "60",
            "-sc_threshold",
            "0",
            "-frames:v",
            str(num_frames),
            "-movflags",
            "+faststart",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-f",
            "mp4",
            str(path),
        ]
        self.path = path
        self.num_frames = num_frames
        self.frames_written = 0
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        if self.process.stdin is None:
            self.process.kill()
            self.process.wait()
            raise RuntimeError("Unable to open ffmpeg stdin")

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("Encoder input must be canonical uint8 RGB")
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.frames_written += 1

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.close()
        return_code = self.process.wait()
        if self.frames_written != self.num_frames:
            raise ValueError(
                f"Expected {self.num_frames} encoded frames, got {self.frames_written}"
            )
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed while encoding {self.path}")

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


class RawVideoDecoder:
    def __init__(self, path: Path, *, ffmpeg: str, num_frames: int) -> None:
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        self.path = path
        self.num_frames = num_frames
        self.frames_read = 0
        self.frame_bytes = WIDTH * HEIGHT * 3
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE)
        if self.process.stdout is None:
            self.process.kill()
            self.process.wait()
            raise RuntimeError("Unable to open ffmpeg stdout")

    def read(self) -> np.ndarray:
        if self.frames_read >= self.num_frames:
            raise ValueError(f"Read beyond declared frame count for {self.path}")
        assert self.process.stdout is not None
        payload = self.process.stdout.read(self.frame_bytes)
        if len(payload) != self.frame_bytes:
            raise ValueError(
                f"Decoded short frame for {self.path}: {len(payload)} bytes"
            )
        self.frames_read += 1
        return np.frombuffer(payload, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3).copy()

    def close(self) -> None:
        assert self.process.stdout is not None
        extra = self.process.stdout.read(1)
        return_code = self.process.wait()
        if self.frames_read != self.num_frames or extra:
            raise ValueError(
                f"Decoded frame count mismatch for {self.path}: "
                f"expected {self.num_frames}, read {self.frames_read}"
            )
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed while decoding {self.path}")

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def _fraction(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(Fraction(int(numerator), int(denominator)))


def _probe(path: Path, ffprobe: str) -> VideoAudit:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise ValueError(f"{path} must contain exactly one video stream")
    if audio:
        raise ValueError(f"{path} must not contain audio")
    video = videos[0]
    if video.get("nb_frames") in (None, "N/A"):
        raise ValueError(f"{path} must declare nb_frames")
    return VideoAudit(
        codec=str(video.get("codec_name")),
        pixel_format=str(video.get("pix_fmt")),
        width=int(video.get("width")),
        height=int(video.get("height")),
        fps=_fraction(str(video.get("avg_frame_rate"))),
        num_frames=int(video.get("nb_frames")),
        has_audio=False,
    )


def audit_pair(
    input_path: Path,
    target_path: Path,
    *,
    ffprobe: str,
    expected_frames: int,
) -> PairAudit:
    input_audit = _probe(input_path, ffprobe)
    target_audit = _probe(target_path, ffprobe)
    for path, audit in ((input_path, input_audit), (target_path, target_audit)):
        if audit.codec != "h264" or audit.pixel_format != "yuv420p":
            raise ValueError(f"{path} must be H.264/yuv420p")
        if (audit.width, audit.height) != (WIDTH, HEIGHT):
            raise ValueError(f"{path} must be {WIDTH}x{HEIGHT}")
        if abs(audit.fps - FPS) > 1e-6:
            raise ValueError(f"{path} must be {FPS} fps")
        if audit.num_frames != expected_frames:
            raise ValueError(
                f"{path} must have {expected_frames} frames, got {audit.num_frames}"
            )
    if input_audit.num_frames != target_audit.num_frames:
        raise ValueError("Input and Target frame counts must match")
    return PairAudit(input=input_audit, target=target_audit)
