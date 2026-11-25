"""Lossless original RGB frame encoding and complete decoded-pixel checks."""

import hashlib
import json
import subprocess
from .config import WIDTH, HEIGHT, FPS, FRAMES


def encode(frames_directory, output):
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-n",
            "-framerate",
            str(FPS),
            "-start_number",
            "1",
            "-i",
            str(frames_directory / "%02d.png"),
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "veryfast",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-frames:v",
            str(FRAMES),
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def verify_pixels(path, expected_hashes):
    if len(expected_hashes) != FRAMES:
        raise ValueError("Exactly 30 original pixel hashes required")
    frames = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )["frames"]
    if len(frames) != FRAMES or any(
        abs(float(frame["best_effort_timestamp_time"]) - i / FPS) > 0.00001
        for i, frame in enumerate(frames)
    ):
        raise ValueError("Decoded frame timing differs from fixed 30 fps order")
    size = WIDTH * HEIGHT * 3
    with subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    ) as process:
        try:
            for expected in expected_hashes:
                data = bytearray()
                while len(data) < size:
                    chunk = process.stdout.read(size - len(data))
                    if not chunk:
                        raise ValueError("Decoded frame truncated or missing")
                    data.extend(chunk)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Decoded RGB frame differs from original pixels")
            if process.stdout.read(1):
                raise ValueError("Unexpected extra decoded frame")
            if process.wait() != 0:
                raise ValueError("Video decoder failed")
        except BaseException:
            process.kill()
            process.wait()
            raise
