from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def probe_mp4(path: str | Path) -> dict[str, Any]:
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - dependency preflight
        raise RuntimeError("install requirements.txt before probing media") from exc
    media_path = Path(path)
    reader = imageio_ffmpeg.read_frames(str(media_path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
    finally:
        reader.close()
    frame_count, duration = imageio_ffmpeg.count_frames_and_secs(str(media_path))
    width, height = metadata["size"]
    return {
        "codec": metadata.get("codec"),
        "pixel_format": metadata.get("pix_fmt"),
        "width": int(width),
        "height": int(height),
        "fps": float(metadata["fps"]),
        "num_frames": int(frame_count),
        "duration_seconds": float(duration),
        "rotation": int(metadata.get("rotate", 0)),
    }


def write_mp4(frames: np.ndarray, path: str | Path, fps: float) -> None:
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("video writer requires uint8 TxHxWx3 frames")
    if frames.shape[0] <= 0 or fps <= 0:
        raise ValueError("video writer requires non-empty frames and positive FPS")
    height, width = frames.shape[1:3]
    if width % 2 or height % 2:
        raise ValueError("browser-compatible yuv420p output requires even geometry")
    try:
        import imageio_ffmpeg
    except ImportError as exc:  # pragma: no cover - dependency preflight
        raise RuntimeError("install requirements.txt before encoding media") from exc
    output = Path(path)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=1,
        output_params=[
            "-preset",
            "medium",
            "-crf",
            "18",
            "-threads",
            "1",
            "-an",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()
    if not output.is_file() or output.stat().st_size <= 0:
        raise ValueError("video encoder did not create a non-empty MP4")
