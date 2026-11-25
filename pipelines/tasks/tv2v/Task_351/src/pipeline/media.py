from __future__ import annotations

from pathlib import Path
from typing import Iterable

import imageio_ffmpeg
import numpy as np


def write_h264(path: Path, frames: Iterable[np.ndarray], *, width: int, height: int, fps: int) -> int:
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p", macro_block_size=1,
        output_params=[
            "-threads", "1", "-g", str(fps), "-keyint_min", str(fps),
            "-sc_threshold", "0", "-map_metadata", "-1", "-metadata", "encoder=",
            "-movflags", "+faststart", "-crf", "18", "-preset", "medium",
        ],
    )
    writer.send(None)
    count = 0
    try:
        for frame in frames:
            array = np.asarray(frame, dtype=np.uint8)
            if array.shape != (height, width, 3):
                raise ValueError(f"unexpected frame shape {array.shape}")
            writer.send(array.tobytes())
            count += 1
    finally:
        writer.close()
    if count == 0 or not path.is_file() or path.stat().st_size == 0:
        raise ValueError("video encoder produced no usable media")
    return count


def probe_video(path: Path) -> dict[str, float | int | str]:
    frame_count, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    if frame_count <= 0 or seconds <= 0:
        raise ValueError(f"invalid video: {path}")
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    decoded = sum(1 for _ in reader)
    size = metadata["size"]
    return {
        "codec": str(metadata["codec"]), "pixel_format": str(metadata["pix_fmt"]),
        "width": int(size[0]), "height": int(size[1]), "fps": float(metadata["fps"]),
        "num_frames": int(frame_count), "decoded_frames": int(decoded), "duration_seconds": float(seconds),
    }
