from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image

from .config import (
    ENCODING_CODEC,
    ENCODING_COLOR,
    ENCODING_CREATION_TIME,
    ENCODING_CRF,
    ENCODING_MOVFLAGS,
    ENCODING_PIXEL_FORMAT,
    ENCODING_PRESET,
    ENCODING_THREADS,
    ENCODING_X264_PARAMS,
)


def _parse_rate(value: str) -> float:
    numerator, separator, denominator = value.partition("/")
    if separator:
        denominator_value = float(denominator)
        if denominator_value == 0:
            raise ValueError(f"invalid media rate: {value}")
        return float(numerator) / denominator_value
    return float(value)


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec: str
    pixel_format: str
    audio_streams: int
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None


def ffmpeg_version(executable: str) -> str:
    result = subprocess.run(
        [executable, "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    first = result.stdout.splitlines()[0].strip()
    if not first:
        raise ValueError("ffmpeg version output is empty")
    return first


def probe_video(path: Path, ffprobe: str) -> VideoFacts:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise ValueError(f"ffprobe returned no stream list for {path}")
    videos = [item for item in streams if item.get("codec_type") == "video"]
    audios = [item for item in streams if item.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise ValueError(f"{path} must contain exactly one video stream")
    video = videos[0]
    frame_value = video.get("nb_frames")
    if frame_value in (None, "N/A"):
        raise ValueError(f"{path} does not expose an exact frame count")
    duration_value = video.get("duration")
    if duration_value in (None, "N/A"):
        raise ValueError(f"{path} does not expose an exact duration")
    return VideoFacts(
        width=int(video["width"]),
        height=int(video["height"]),
        fps=_parse_rate(str(video["avg_frame_rate"])),
        num_frames=int(frame_value),
        duration_seconds=float(duration_value),
        codec=str(video.get("codec_name") or ""),
        pixel_format=str(video.get("pix_fmt") or ""),
        audio_streams=len(audios),
        color_space=(str(video["color_space"]) if video.get("color_space") else None),
        color_transfer=(
            str(video["color_transfer"]) if video.get("color_transfer") else None
        ),
        color_primaries=(
            str(video["color_primaries"]) if video.get("color_primaries") else None
        ),
    )


def require_video_facts(
    facts: VideoFacts,
    *,
    width: int,
    height: int,
    fps: float,
    num_frames: int,
) -> None:
    expected = (width, height, fps, num_frames)
    observed = (facts.width, facts.height, facts.fps, facts.num_frames)
    if observed != expected:
        raise ValueError(
            f"video facts mismatch: expected={expected}, observed={observed}"
        )
    expected_duration = num_frames / fps
    if not math.isfinite(facts.duration_seconds) or not math.isclose(
        facts.duration_seconds, expected_duration, abs_tol=1e-6
    ):
        raise ValueError(
            "video duration mismatch: "
            f"expected={expected_duration}, observed={facts.duration_seconds}"
        )
    if facts.codec != "h264" or facts.pixel_format != ENCODING_PIXEL_FORMAT:
        raise ValueError(
            f"video must be H.264 yuv444p, observed {facts.codec} {facts.pixel_format}"
        )
    if facts.audio_streams != 0:
        raise ValueError("canonical video must not contain audio")
    if (
        facts.color_space != ENCODING_COLOR
        or facts.color_transfer != ENCODING_COLOR
        or facts.color_primaries != ENCODING_COLOR
    ):
        raise ValueError("video must declare BT.709 space/transfer/primaries")


class RawVideoEncoder:
    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        fps: float,
        ffmpeg: str,
    ) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.ffmpeg = ffmpeg
        self.frame_count = 0
        command = [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{fps:g}",
            "-i",
            "-",
            "-map_metadata",
            "-1",
            "-an",
            "-vf",
            f"scale=out_color_matrix={ENCODING_COLOR}:out_range=tv",
            "-c:v",
            ENCODING_CODEC,
            "-preset",
            ENCODING_PRESET,
            "-crf",
            str(ENCODING_CRF),
            "-pix_fmt",
            ENCODING_PIXEL_FORMAT,
            "-color_primaries",
            ENCODING_COLOR,
            "-color_trc",
            ENCODING_COLOR,
            "-colorspace",
            ENCODING_COLOR,
            "-threads",
            str(ENCODING_THREADS),
            "-x264-params",
            ENCODING_X264_PARAMS,
            "-movflags",
            ENCODING_MOVFLAGS,
            "-metadata",
            f"creation_time={ENCODING_CREATION_TIME}",
            "-y",
            str(path),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, image: Image.Image) -> None:
        if image.mode != "RGB":
            image = image.convert("RGB")
        if image.size != (self.width, self.height):
            raise ValueError(
                f"encoder frame geometry mismatch: {image.size} != "
                f"{(self.width, self.height)}"
            )
        if self.process.stdin is None:
            raise RuntimeError("ffmpeg stdin is unavailable")
        try:
            self.process.stdin.write(image.tobytes())
        except BrokenPipeError as error:
            self._raise_failure(error)
        self.frame_count += 1

    def _raise_failure(self, error: Exception | None = None) -> None:
        stderr = b""
        if self.process.stderr is not None:
            stderr = self.process.stderr.read()
            self.process.stderr.close()
        message = stderr.decode("utf-8", errors="replace").strip()
        if error is None:
            raise RuntimeError(f"ffmpeg encoding failed: {message}")
        raise RuntimeError(f"ffmpeg encoding failed: {message}") from error

    def finish(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        return_code = self.process.wait()
        if return_code != 0:
            self._raise_failure()
        if self.process.stderr is not None:
            self.process.stderr.close()
        if (
            self.frame_count == 0
            or not self.path.is_file()
            or self.path.stat().st_size == 0
        ):
            raise ValueError("ffmpeg produced an empty video")

    def abort(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if self.process.stderr is not None:
            self.process.stderr.close()


class RawVideoDecoder:
    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        ffmpeg: str,
    ) -> None:
        self.width = width
        self.height = height
        self.frame_bytes = width * height * 3
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def __iter__(self) -> Iterator[bytes]:
        if self.process.stdout is None:
            raise RuntimeError("ffmpeg stdout is unavailable")
        while True:
            chunks: list[bytes] = []
            remaining = self.frame_bytes
            while remaining:
                chunk = self.process.stdout.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            if not chunks:
                break
            data = b"".join(chunks)
            if len(data) != self.frame_bytes:
                raise ValueError("decoded video ended with a partial RGB frame")
            yield data
        return_code = self.process.wait()
        if return_code != 0:
            stderr = b""
            if self.process.stderr is not None:
                stderr = self.process.stderr.read()
                self.process.stderr.close()
            if self.process.stdout is not None:
                self.process.stdout.close()
            raise RuntimeError(
                "ffmpeg decoding failed: "
                + stderr.decode("utf-8", errors="replace").strip()
            )
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.stderr is not None:
            self.process.stderr.close()

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()
        if self.process.stderr is not None:
            self.process.stderr.close()
