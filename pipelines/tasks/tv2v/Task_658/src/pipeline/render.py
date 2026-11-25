"""Deterministic FFmpeg rendering for Task 658."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Mapping

from .config import DEFAULT_CONFIG, PipelineConfig
from .source import PipelineError


def zoom_expression(amplitude_percent: int, window_frames: int) -> str:
    if amplitude_percent <= 0 or window_frames < 2:
        raise PipelineError("breathing amplitude/window is invalid")
    amplitude = amplitude_percent / 100.0
    return (
        f"1+{amplitude:.2f}*(0.5-0.5*cos(2*PI*on/{window_frames - 1}))"
    )


def filter_graph(
    candidate: Mapping[str, Any], config: PipelineConfig = DEFAULT_CONFIG
) -> str:
    start = int(candidate["source_start_frame"])
    end = int(candidate["source_end_frame_exclusive"])
    width = int(candidate["output_width"])
    height = int(candidate["output_height"])
    amplitude = int(candidate["breathing_amplitude_percent"])
    if end - start != config.window_frames:
        raise PipelineError("candidate source window differs")
    dynamic_zoom = zoom_expression(amplitude, config.window_frames)
    maximum_zoom = 1.0 + amplitude / 100.0
    common = (
        "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d=1:s={width}x{height}:fps={config.fps},setsar=1"
    )
    return (
        f"[0:v]trim=start_frame={start}:end_frame={end},"
        "setpts=PTS-STARTPTS,split=2[input_base][target_base];"
        f"[input_base]zoompan=z='{dynamic_zoom}':{common}[input_video];"
        f"[target_base]zoompan=z='{maximum_zoom:.2f}':{common}[target_video]"
    )


def render_pair(
    source: Path,
    input_path: Path,
    target_path: Path,
    candidate: Mapping[str, Any],
    *,
    ffmpeg: str = "ffmpeg",
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if input_path.exists() or target_path.exists():
        raise PipelineError("render destination must not already exist")
    output_options = [
        "-an",
        "-c:v",
        config.video_codec,
        "-preset",
        config.video_preset,
        "-crf",
        str(config.video_crf),
        "-pix_fmt",
        config.video_pixel_format,
        "-threads",
        str(config.video_threads),
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
    ]
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-i",
        str(source),
        "-filter_complex",
        filter_graph(candidate, config),
        "-map",
        "[input_video]",
        *output_options,
        str(input_path),
        "-map",
        "[target_video]",
        *output_options,
        str(target_path),
    ]
    subprocess.run(command, check=True)
