from __future__ import annotations

import os
import shutil


def ffmpeg_binary() -> str:
    configured = os.environ.get("FFMPEG_BIN")
    if configured:
        return configured
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise FileNotFoundError(
            "ffmpeg was not found; install requirements.lock.txt or set FFMPEG_BIN"
        ) from exc


def ffprobe_binary() -> str | None:
    configured = os.environ.get("FFPROBE_BIN")
    if configured:
        return configured
    return shutil.which("ffprobe")
