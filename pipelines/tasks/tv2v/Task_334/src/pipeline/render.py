"""Lossless-timeline hard-cut rendering for Task_334."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg

from core.base import probe_video

from .candidates import ShotSegment
from .config import (
    ENCODE_CRF,
    ENCODE_PRESET,
    FPS,
    HEIGHT,
    NUM_FRAMES,
    PIXEL_FORMAT,
    VIDEO_CODEC,
    WIDTH,
)


@lru_cache(maxsize=64)
def validate_raw_video(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"Raw source video is missing or empty: {path}")
    observed = probe_video(path)
    if (
        observed["width"] != WIDTH
        or observed["height"] != HEIGHT
        or observed["num_frames"] != NUM_FRAMES
        or abs(float(observed["fps"]) - FPS) > 1e-6
    ):
        raise ValueError(
            f"Raw source video violates the 1280x1280/81-frame/15-fps contract: {path}"
        )


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def render_input(source: Path, output: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    _run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-frames:v",
            str(NUM_FRAMES),
            "-vf",
            f"format={PIXEL_FORMAT}",
            "-r",
            f"{FPS:g}",
            "-c:v",
            "libx264",
            "-preset",
            ENCODE_PRESET,
            "-crf",
            str(ENCODE_CRF),
            "-movflags",
            "+faststart",
            str(output),
        ]
    )


def render_target(
    scene_videos: Path, segments: tuple[ShotSegment, ...], output: Path
) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for segment in segments:
        command.extend(["-i", str(scene_videos / f"{segment.camera}.mp4")])
    filters: list[str] = []
    labels: list[str] = []
    for index, segment in enumerate(segments):
        label = f"shot{index}"
        labels.append(f"[{label}]")
        filters.append(
            f"[{index}:v]trim=start_frame={segment.start_frame}:"
            f"end_frame={segment.end_frame + 1},setpts=PTS-STARTPTS[{label}]"
        )
    filters.append(
        "".join(labels)
        + f"concat=n={len(segments)}:v=1:a=0,format={PIXEL_FORMAT}[target]"
    )
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[target]",
            "-an",
            "-frames:v",
            str(NUM_FRAMES),
            "-r",
            f"{FPS:g}",
            "-c:v",
            "libx264",
            "-preset",
            ENCODE_PRESET,
            "-crf",
            str(ENCODE_CRF),
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    _run(command)


def validate_rendered_video(path: Path) -> None:
    observed = probe_video(path)
    if (
        observed["width"] != WIDTH
        or observed["height"] != HEIGHT
        or observed["num_frames"] != NUM_FRAMES
        or abs(float(observed["fps"]) - FPS) > 1e-6
        or observed["codec"] != VIDEO_CODEC
        or observed["pixel_format"] != PIXEL_FORMAT
    ):
        raise ValueError(f"rendered video violates the frozen media contract: {path}")
