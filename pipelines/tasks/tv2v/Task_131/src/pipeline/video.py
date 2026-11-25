from __future__ import annotations

import subprocess
from pathlib import Path

from .config import (
    INPUT_SOURCE_FRAMES,
    SOURCE_FPS,
)


def render_pair(
    *,
    ffmpeg: str,
    source_url: str,
    episode_from_timestamp: float,
    input_start_source_frame: int,
    episode_length: int,
    split_source_frame: int,
    input_path: Path,
    target_path: Path,
) -> None:
    if input_start_source_frame != split_source_frame - INPUT_SOURCE_FRAMES:
        raise ValueError("Input window does not end at split")
    if not 0 <= input_start_source_frame < split_source_frame < episode_length:
        raise ValueError("Invalid source windows")
    source_start = (
        episode_from_timestamp + input_start_source_frame / SOURCE_FPS
    )
    target_end_relative = episode_length - input_start_source_frame
    split_relative = split_source_frame - input_start_source_frame
    filter_complex = (
        f"[0:v]split=2[inputbase][targetbase];"
        f"[inputbase]trim=start_frame=0:end_frame={split_relative},"
        f"setpts=PTS-STARTPTS,format=yuv420p[input];"
        f"[targetbase]trim=start_frame={split_relative}:"
        f"end_frame={target_end_relative},"
        f"setpts=PTS-STARTPTS,format=yuv420p[target]"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{source_start:.9f}",
        "-i",
        source_url,
        "-filter_complex",
        filter_complex,
        "-map",
        "[input]",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(input_path),
        "-map",
        "[target]",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-y",
        str(target_path),
    ]
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise ValueError("ffmpeg_render_failed")
