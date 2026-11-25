from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import MAX_PSNR_DB, MIN_PSNR_DB, MIN_SSIM


@dataclass(frozen=True)
class PairAudit:
    width: int
    height: int
    fps: float
    num_frames: int
    input_codec: str
    target_codec: str
    input_pixel_format: str
    target_pixel_format: str
    psnr_db: float
    ssim: float


@dataclass(frozen=True)
class DecodedTimeline:
    num_frames: int
    start_seconds: float
    end_seconds: float
    frame_timestamps: tuple[float, ...]
    frame_durations: tuple[float, ...]


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True)


def _probe(path: Path) -> dict:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,nb_read_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_frames") or stream.get("nb_read_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"could not count frames: {path}")
    return {
        "codec": stream["codec_name"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "pixel_format": stream["pix_fmt"],
        "fps": int(numerator) / int(denominator),
        "num_frames": int(frames),
    }


def probe_decoded_timeline(path: Path) -> DecodedTimeline:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time,pkt_duration_time",
            "-of",
            "json",
            str(path),
        ]
    )
    frames: list[dict[str, Any]] = json.loads(result.stdout).get("frames", [])
    if not frames:
        raise ValueError(f"no decodable video frames: {path}")
    timestamps: list[float] = []
    durations: list[float] = []
    for index, frame in enumerate(frames):
        raw_timestamp = frame.get("best_effort_timestamp_time")
        if raw_timestamp is None:
            raise ValueError(f"missing decoded timestamp at frame {index}: {path}")
        timestamps.append(float(raw_timestamp))
        raw_duration = frame.get("pkt_duration_time")
        durations.append(float(raw_duration) if raw_duration is not None else 0.0)
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError(f"non-increasing decoded timestamps: {path}")
    fallback_duration = (
        timestamps[-1] - timestamps[-2]
        if len(timestamps) > 1
        else max(durations[-1], 0.0)
    )
    last_duration = durations[-1] if durations[-1] > 0 else fallback_duration
    if last_duration <= 0:
        raise ValueError(f"cannot determine final frame duration: {path}")
    return DecodedTimeline(
        num_frames=len(frames),
        start_seconds=timestamps[0],
        end_seconds=timestamps[-1] + last_duration,
        frame_timestamps=tuple(timestamps),
        frame_durations=tuple(durations),
    )


def _metric(input_path: Path, target_path: Path, name: str) -> float:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(input_path),
            "-i",
            str(target_path),
            "-lavfi",
            name,
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    pattern = r"average:([0-9.]+)" if name == "psnr" else r"All:([0-9.]+)"
    match = re.search(pattern, result.stderr)
    if not match:
        raise ValueError(f"unable to parse {name} output")
    return float(match.group(1))


def make_target_segment(
    source: Path, target: Path, start_frame: int, end_frame: int
) -> None:
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError("invalid frame range")
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "1",
            "-g",
            "81",
            "-keyint_min",
            "81",
            "-sc_threshold",
            "0",
            "-fps_mode",
            "passthrough",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-movflags",
            "+faststart",
            str(target),
        ]
    )


def encode_input(source: Path, output: Path, crf: int) -> None:
    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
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
            "81",
            "-keyint_min",
            "81",
            "-sc_threshold",
            "0",
            "-fps_mode",
            "passthrough",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "90000",
            str(output),
        ]
    )


def audit_pair(input_path: Path, target_path: Path) -> PairAudit:
    input_probe = _probe(input_path)
    target_probe = _probe(target_path)
    for key in ("width", "height", "fps", "num_frames"):
        if input_probe[key] != target_probe[key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if input_probe["codec"] != "h264" or input_probe["pixel_format"] != "yuv420p":
        raise ValueError("Input must be deterministic H.264 yuv420p")
    psnr = _metric(input_path, target_path, "psnr")
    ssim = _metric(input_path, target_path, "ssim")
    if not MIN_PSNR_DB <= psnr <= MAX_PSNR_DB:
        raise ValueError(f"decoded PSNR {psnr:.6f} outside bounded range")
    if ssim < MIN_SSIM:
        raise ValueError(f"decoded SSIM {ssim:.6f} below bounded floor")
    return PairAudit(
        width=input_probe["width"],
        height=input_probe["height"],
        fps=input_probe["fps"],
        num_frames=input_probe["num_frames"],
        input_codec=input_probe["codec"],
        target_codec=target_probe["codec"],
        input_pixel_format=input_probe["pixel_format"],
        target_pixel_format=target_probe["pixel_format"],
        psnr_db=psnr,
        ssim=ssim,
    )
