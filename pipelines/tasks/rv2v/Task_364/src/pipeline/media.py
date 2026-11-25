"""Deterministic browser-compatible H.264 writer and decoded media audit."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
from collections.abc import Iterable
from pathlib import Path

from PIL import Image

from .config import FPS, WINDOW_FRAMES


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        fallback = shutil.which("ffmpeg")
        if fallback is None:
            raise RuntimeError(
                "ffmpeg unavailable; install pinned requirements or system ffmpeg"
            )
        return fallback


def encode_rgb_frames(
    frames: Iterable[Image.Image],
    destination: Path,
    *,
    width: int,
    height: int,
    expected_count: int = WINDOW_FRAMES,
) -> dict[str, int | float]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-level:v",
        "4.0",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-tag:v",
        "avc1",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-x264-params",
        f"keyint={expected_count}:min-keyint={expected_count}:scenecut=0",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    count = 0
    write_error: Exception | None = None
    try:
        for frame in frames:
            if frame.size != (width, height):
                raise ValueError(f"frame {count} has geometry {frame.size}")
            process.stdin.write(frame.convert("RGB").tobytes())
            count += 1
    except Exception as error:
        write_error = error
    finally:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
    assert process.stderr is not None
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    return_code = process.wait()
    if write_error is not None:
        raise write_error
    if return_code != 0:
        raise RuntimeError(f"ffmpeg encode failed: {stderr.strip()}")
    if count != expected_count:
        raise ValueError(f"expected {expected_count} frames, encoded {count}")
    return validate_media(
        destination,
        expected_width=width,
        expected_height=height,
        expected_count=expected_count,
    )


def validate_media(
    path: Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_count: int = WINDOW_FRAMES,
) -> dict[str, int | float]:
    probe = subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
    )
    video_lines = [
        line for line in probe.stderr.splitlines() if "Stream #" in line and "Video:" in line
    ]
    audio_lines = [
        line for line in probe.stderr.splitlines() if "Stream #" in line and "Audio:" in line
    ]
    if len(video_lines) != 1 or audio_lines:
        raise ValueError(f"media must contain one video stream and no audio: {path}")
    video_description = video_lines[0]
    if not all(
        marker in video_description
        for marker in ("Video: h264 (High)", "(avc1 /", "yuv420p")
    ):
        raise ValueError(f"media codec/profile/pixel format mismatch: {path}")
    _validate_moov_first(path)
    result = subprocess.run(
        [
            ffmpeg_executable(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"media decode failed: {path}: {result.stderr.strip()}")
    lines = result.stdout.splitlines()
    dimensions = next((line for line in lines if line.startswith("#dimensions")), "")
    timebase = next((line for line in lines if line.startswith("#tb")), "")
    frame_lines = [line for line in lines if line and not line.startswith("#")]
    if not re.search(rf"\b{expected_width}x{expected_height}\b", dimensions):
        raise ValueError(f"unexpected decoded geometry: {path}: {dimensions}")
    if not re.search(rf"\b1/{FPS}\b", timebase):
        raise ValueError(f"unexpected decoded timebase: {path}: {timebase}")
    if len(frame_lines) != expected_count:
        raise ValueError(
            f"unexpected decoded frame count: {path}: {len(frame_lines)}"
        )
    return {
        "width": expected_width,
        "height": expected_height,
        "fps": FPS,
        "num_frames": expected_count,
    }


def _validate_moov_first(path: Path) -> None:
    atoms: list[bytes] = []
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        offset = 0
        while offset < file_size:
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError(f"truncated MP4 atom header: {path}")
            size, atom_type = struct.unpack(">I4s", header)
            header_size = 8
            if size == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    raise ValueError(f"truncated extended MP4 atom: {path}")
                size = struct.unpack(">Q", extended)[0]
                header_size = 16
            elif size == 0:
                size = file_size - offset
            if size < header_size or offset + size > file_size:
                raise ValueError(f"invalid MP4 atom size: {path}")
            atoms.append(atom_type)
            stream.seek(offset + size)
            offset += size
    if b"ftyp" not in atoms or b"moov" not in atoms or b"mdat" not in atoms:
        raise ValueError(f"required MP4 atoms missing: {path}")
    if atoms.index(b"moov") > atoms.index(b"mdat"):
        raise ValueError(f"MP4 is not moov-first: {path}")
