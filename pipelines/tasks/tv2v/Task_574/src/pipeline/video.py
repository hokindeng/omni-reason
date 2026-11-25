"""Deterministic bounded-memory encoding and full decoded Target-byte audit."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def encode(path, frames, target=False):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1242x376",
        "-framerate",
        "10",
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
    ]
    if target:
        cmd += [
            "-c:v",
            "libvpx-vp9",
            "-lossless",
            "1",
            "-pix_fmt",
            "gbrp",
            "-colorspace",
            "rgb",
            "-color_range",
            "pc",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-deadline",
            "good",
            "-cpu-used",
            "4",
            "-lag-in-frames",
            "0",
        ]
    else:
        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
        ]
    cmd += ["-threads", "1", "-movflags", "+faststart", str(path)]
    h = hashlib.sha256()
    count = 0
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
        )
        try:
            for frame in frames:
                if frame.dtype != np.uint8 or frame.shape != (376, 1242, 3):
                    raise ValueError("invalid encoded frame")
                data = frame.tobytes()
                proc.stdin.write(data)
                h.update(data)
                count += 1
            proc.stdin.close()
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode())
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    if count == 0:
        raise ValueError("empty video")
    return {"num_frames": count, "mapped_rgb_sha256": h.hexdigest(), "command": cmd}


def decode_audit(path, expected_frames, expected_rgb_sha256=None):
    frames = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    info = next(frames)
    frames.close()
    if (
        tuple(info["size"]) != (1242, 376)
        or info["fps"] != 10
        or abs(info["duration"] - expected_frames / 10) > 0.01
    ):
        raise ValueError("decoded media metadata differs from contract")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-i",
        str(path),
        "-an",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    h = hashlib.sha256()
    frame_bytes = 1242 * 376 * 3
    count = 0
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        try:
            while True:
                data = proc.stdout.read(frame_bytes)
                if not data:
                    break
                if len(data) != frame_bytes:
                    raise ValueError("partial or wrong-size decoded frame")
                h.update(data)
                count += 1
            if proc.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode())
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    if count != expected_frames:
        raise ValueError("decoded frame count mismatch")
    if expected_rgb_sha256 is not None and h.hexdigest() != expected_rgb_sha256:
        raise ValueError("Target RGB channels changed in codec round trip")
    return {
        "num_frames": count,
        "decoded_rgb_sha256": h.hexdigest(),
        "exact_target_mapping": expected_rgb_sha256 is not None,
    }
