"""Deterministic source extraction and media probing."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import config


def run(command: list[str], *, cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def extract_input(source: Path, destination: Path, *, start_frame: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    end_frame = start_frame + config.SOURCE_WINDOW_FRAMES
    video_filter = (
        f"fps={config.SOURCE_FPS}:round=down,"
        f"trim=start_frame={start_frame}:end_frame={end_frame},"
        "setpts=PTS-STARTPTS,"
        f"fps={config.OUTPUT_FPS}:round=down"
    )
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            video_filter,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    observed = probe_video(destination)
    expected = {
        "width": config.WIDTH,
        "height": config.HEIGHT,
        "fps": float(config.OUTPUT_FPS),
        "num_frames": config.OUTPUT_FRAMES,
        "audio_streams": 0,
    }
    for key, value in expected.items():
        if observed[key] != value:
            raise RuntimeError(f"extracted input {key} mismatch: {observed[key]} != {value}")


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    videos = [stream for stream in payload["streams"] if stream["codec_type"] == "video"]
    audios = [stream for stream in payload["streams"] if stream["codec_type"] == "audio"]
    if len(videos) != 1:
        raise ValueError(f"{path} must contain exactly one video stream")
    video = videos[0]
    frame_text = video.get("nb_read_frames") or video.get("nb_frames")
    if frame_text in (None, "N/A"):
        raise ValueError(f"ffprobe did not report a frame count for {path}")
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": float(Fraction(video["avg_frame_rate"])),
        "num_frames": int(frame_text),
        "duration": float(video.get("duration") or payload["format"]["duration"]),
        "codec": video["codec_name"],
        "pix_fmt": video.get("pix_fmt"),
        "audio_streams": len(audios),
    }


def assert_pair(input_path: Path, target_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = probe_video(input_path)
    target = probe_video(target_path)
    for field in ("width", "height", "fps", "num_frames"):
        if source[field] != target[field]:
            raise ValueError(f"Input/Target {field} mismatch")
    if source["audio_streams"] or target["audio_streams"]:
        raise ValueError("formal media must not contain audio")
    if abs(source["duration"] - target["duration"]) > 1 / config.OUTPUT_FPS:
        raise ValueError("Input/Target duration mismatch")
    return source, target
