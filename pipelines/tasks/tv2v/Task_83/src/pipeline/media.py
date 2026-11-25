from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .config import PipelineConfig


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True)


def probe_video(path: Path) -> dict[str, Any]:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"no video stream: {path}")
    stream = streams[0]
    frame_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not frame_text or frame_text == "N/A":
        raise ValueError(f"frame count unavailable: {path}")
    num, den = stream["avg_frame_rate"].split("/", 1)
    fps = float(num) / float(den)
    if fps <= 0:
        raise ValueError(f"invalid frame rate: {path}")
    return {
        "codec_name": stream.get("codec_name"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "pix_fmt": stream.get("pix_fmt"),
        "fps": fps,
        "fps_fraction": stream["avg_frame_rate"],
        "frames": int(frame_text),
        "duration": float(stream["duration"]),
    }


def render_observations(
    source_images: list[Path],
    destination: Path,
    config: PipelineConfig,
) -> None:
    if len(source_images) != config.source_observations_per_half:
        raise ValueError("each Task 83 half requires the configured source observation count")
    concat_path = destination.with_suffix(".ffconcat")
    duration = config.output_frames_per_observation / config.output_fps
    lines: list[str] = ["ffconcat version 1.0"]
    for image in source_images:
        escaped = image.resolve().as_posix().replace("'", "'\\''")
        lines.extend((f"file '{escaped}'", f"duration {duration:.12f}"))
    final_image = source_images[-1].resolve().as_posix().replace("'", "'\\''")
    lines.append(f"file '{final_image}'")
    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_path),
            "-an",
            "-vf",
            (f"fps={config.output_fps},"
             f"scale={config.output_width}:{config.output_height}:flags=lanczos:"
             "in_range=full:out_range=tv,format=yuv420p"),
            "-frames:v",
            str(config.half_output_frames),
            "-c:v",
            "libx264",
            "-preset",
            config.preset,
            "-crf",
            str(config.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )


def validate_output(path: Path, config: PipelineConfig) -> dict[str, Any]:
    probe = probe_video(path)
    expected = config.half_output_frames
    if probe["frames"] != expected:
        raise ValueError(f"expected {expected} frames, got {probe['frames']}: {path}")
    if probe["codec_name"] != "h264" or probe["pix_fmt"] != "yuv420p":
        raise ValueError(f"expected H.264/yuv420p: {path}")
    if (probe["width"], probe["height"]) != (config.output_width, config.output_height):
        raise ValueError(f"unexpected output geometry: {path}")
    if abs(probe["fps"] - config.output_fps) > 1e-6:
        raise ValueError(f"unexpected output FPS: {path}")
    return probe
