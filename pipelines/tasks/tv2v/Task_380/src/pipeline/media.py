"""Streaming deterministic H.264 pair encoding and media probing."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import imageio_ffmpeg
from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    video_streams: int
    audio_streams: int
    data_streams: int

    def media_dict(self, name: str) -> dict[str, int | float | str]:
        return {
            "file": name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _rate(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    return float(Fraction(value))


def ffmpeg_executable() -> str:
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def _probe_with_ffmpeg(path: str | Path) -> VideoProbe:
    result = subprocess.run(
        [
            ffmpeg_executable(),
            "-nostdin",
            "-hide_banner",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-f",
            "null",
            "-",
            "-progress",
            "pipe:1",
            "-nostats",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"ffmpeg probe/decode failed: {result.stderr.strip()}")
    input_description = result.stderr.split("Stream mapping:", 1)[0]
    stream_lines = [
        line.strip() for line in input_description.splitlines() if "Stream #" in line
    ]
    video_lines = [line for line in stream_lines if "Video:" in line]
    audio_streams = sum("Audio:" in line for line in stream_lines)
    data_streams = sum("Data:" in line for line in stream_lines)
    if len(video_lines) != 1:
        raise ValueError("media must contain exactly one video stream")
    line = video_lines[0]
    codec_match = re.search(r"Video:\s*([^\s,(]+)", line)
    pixel_match = re.search(r",\s*([a-zA-Z0-9_]+)(?:\([^)]*\))?,\s*\d+x\d+", line)
    geometry_match = re.search(r"(?:,|\s)(\d+)x(\d+)(?:[\s,])", line)
    fps_match = re.search(r"([0-9.]+)\s+fps", line)
    progress: dict[str, str] = {}
    for row in result.stdout.splitlines():
        if "=" in row:
            key, value = row.split("=", 1)
            progress[key] = value
    if (
        not all((codec_match, pixel_match, geometry_match, fps_match))
        or "frame" not in progress
    ):
        raise ValueError(f"could not parse ffmpeg media probe: {line}")
    fps = float(fps_match.group(1))
    frames = int(progress["frame"])
    width, height = int(geometry_match.group(1)), int(geometry_match.group(2))
    return VideoProbe(
        width=width,
        height=height,
        fps=fps,
        num_frames=frames,
        duration_seconds=frames / fps,
        codec_name=codec_match.group(1),
        pixel_format=pixel_match.group(1),
        video_streams=1,
        audio_streams=audio_streams,
        data_streams=data_streams,
    )


def probe_video(path: str | Path) -> VideoProbe:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return _probe_with_ffmpeg(path)
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
        streams = payload["streams"]
        videos = [stream for stream in streams if stream.get("codec_type") == "video"]
        if len(videos) != 1:
            raise ValueError("media must contain exactly one video stream")
        video = videos[0]
        fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
        frames = int(video.get("nb_read_frames") or video.get("nb_frames"))
        duration = float(video.get("duration") or payload["format"]["duration"])
        width, height = int(video["width"]), int(video["height"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("ffprobe returned incomplete media data") from exc
    if not all(
        math.isfinite(float(value)) and float(value) > 0
        for value in (width, height, fps, frames, duration)
    ):
        raise ValueError("media contains invalid probe values")
    return VideoProbe(
        width=width,
        height=height,
        fps=fps,
        num_frames=frames,
        duration_seconds=duration,
        codec_name=str(video.get("codec_name") or ""),
        pixel_format=str(video.get("pix_fmt") or ""),
        video_streams=1,
        audio_streams=sum(stream.get("codec_type") == "audio" for stream in streams),
        data_streams=sum(stream.get("codec_type") == "data" for stream in streams),
    )


def _command(destination: Path, config: PipelineConfig) -> list[str]:
    return [
        ffmpeg_executable(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{config.width}x{config.height}",
        "-r",
        str(config.output_fps),
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-frames:v",
        str(config.window_frames),
        "-c:v",
        config.video_codec,
        "-preset",
        config.encoder_preset,
        "-crf",
        str(config.encoder_crf),
        "-pix_fmt",
        config.video_pixel_format,
        "-threads",
        str(config.encoder_threads),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(destination),
    ]


def encode_pair(
    frame_pairs: Iterable[tuple[Image.Image, Image.Image]],
    input_path: str | Path,
    target_path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, VideoProbe]:
    config.validate(frozen_geometry=False)
    input_destination, target_destination = Path(input_path), Path(target_path)
    if input_destination.exists() or target_destination.exists():
        raise FileExistsError("pair encoder refuses to overwrite outputs")
    processes = [
        subprocess.Popen(
            _command(input_destination, config),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ),
        subprocess.Popen(
            _command(target_destination, config),
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ),
    ]
    count = 0
    try:
        for source, target in frame_pairs:
            if (
                source.size != (config.width, config.height)
                or target.size != source.size
            ):
                raise ValueError("frame pair geometry differs from Task 380 config")
            assert processes[0].stdin is not None and processes[1].stdin is not None
            processes[0].stdin.write(source.convert("RGB").tobytes())
            processes[1].stdin.write(target.convert("RGB").tobytes())
            count += 1
        for process in processes:
            assert process.stdin is not None
            process.stdin.close()
        errors = []
        for process in processes:
            assert process.stderr is not None
            error = process.stderr.read().decode("utf-8", "replace")
            process.stderr.close()
            return_code = process.wait()
            errors.append((return_code, error))
        if count != config.window_frames or any(code != 0 for code, _ in errors):
            raise ValueError(f"pair encoding failed at {count} frames: {errors}")
    except Exception:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
        for path in (input_destination, target_destination):
            if path.exists():
                path.unlink()
        raise
    probes = probe_video(input_destination), probe_video(target_destination)
    for probe in probes:
        if (
            (probe.width, probe.height) != (config.width, config.height)
            or abs(probe.fps - config.output_fps) > 0.001
            or probe.num_frames != config.window_frames
            or probe.codec_name != "h264"
            or probe.pixel_format != config.video_pixel_format
            or probe.audio_streams
            or probe.data_streams
        ):
            raise ValueError(f"encoded media violates Task 380 contract: {probe}")
    if probes[0] != probes[1]:
        raise ValueError("Input and Target media probes differ")
    return probes
