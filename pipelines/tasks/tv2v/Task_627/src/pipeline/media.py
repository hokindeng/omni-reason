"""Exact-window decode, bilateral composition, and deterministic H.264 encoding."""

from __future__ import annotations

import hashlib
import itertools
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import imageio_ffmpeg
from PIL import Image


def decode_window(path: Path, start: int, count: int) -> tuple[list[Image.Image], list[str], dict[str, object]]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    width, height = metadata["size"]
    frames: list[Image.Image] = []
    digests: list[str] = []
    try:
        for index, raw in enumerate(reader):
            if index < start:
                continue
            if index >= start + count:
                break
            if len(raw) != width * height * 3:
                raise RuntimeError(f"decoded byte count mismatch: {path} frame {index}")
            digests.append(hashlib.sha256(raw).hexdigest())
            frames.append(Image.frombytes("RGB", (width, height), raw))
    finally:
        reader.close()
    if len(frames) != count:
        raise RuntimeError(f"{path}: decoded {len(frames)} frames, expected {count}")
    return frames, digests, metadata


def compose_bilateral(left: Image.Image, right: Image.Image) -> Image.Image:
    if left.size != right.size:
        raise ValueError(f"left/right tactile dimensions differ: {left.size} vs {right.size}")
    width, height = left.size
    target = Image.new("RGB", (width * 2, height))
    target.paste(left.convert("RGB"), (0, 0))
    target.paste(right.convert("RGB"), (width, 0))
    return target


def encode_h264(frames: Iterable[Image.Image], output: Path, fps: float, frame_count: int) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    iterator = iter(frames)
    first = next(iterator)
    width, height = first.size
    fd, temp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial.mp4", dir=output.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}",
        "-r", f"{fps:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-profile:v", "high", "-pix_fmt", "yuv420p", "-crf", "18",
        "-preset", "medium", "-threads", "1", "-movflags", "+faststart",
        "-map_metadata", "-1", "-frames:v", str(frame_count), str(temp_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    written = 0
    try:
        assert process.stdin is not None
        for image in itertools.chain((first,), iterator):
            if image.size != (width, height):
                raise RuntimeError("frame size drift")
            process.stdin.write(image.convert("RGB").tobytes())
            written += 1
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")
        if written != frame_count:
            raise RuntimeError(f"encoded {written} frames, expected {frame_count}")
        os.link(temp_path, output)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        temp_path.unlink(missing_ok=True)
