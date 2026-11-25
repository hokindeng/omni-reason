from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True)


def encode_images(images: Iterable[Path], output: Path, fps: int, resolution: int, work: Path) -> None:
    images = list(images)
    if not images:
        raise ValueError("cannot_encode_empty_image_sequence")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    suffix = images[0].suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("unsupported_source_image_format")
    for index, image in enumerate(images):
        if not image.is_file() or image.stat().st_size <= 0 or image.suffix.lower() != suffix:
            raise ValueError("missing_empty_or_mixed_source_image")
        os.symlink(image.resolve(), work / f"{index:06d}{suffix}")
    video_filter = (
        f"scale={resolution}:{resolution}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={resolution}:{resolution}:(ow-iw)/2:(oh-ih)/2:color=white,setsar=1,format=yuv420p"
    )
    run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-framerate", str(fps), "-i", str(work / f"%06d{suffix}"), "-vf", video_filter,
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-color_range", "tv", "-movflags", "+faststart", str(output),
    ])
    if not output.is_file() or output.stat().st_size <= 0:
        raise ValueError("video_encoding_failed")
