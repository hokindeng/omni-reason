from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .config import FPS, HEIGHT, NUM_FRAMES, WIDTH


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: float
    num_frames: int
    codec: str
    pixel_format: str
    audio_streams: int

    def as_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
            "codec": self.codec,
            "pixel_format": self.pixel_format,
            "audio_streams": self.audio_streams,
        }


def _rate(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def probe_video(path: Path) -> MediaInfo:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout)["streams"]
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(video) != 1:
        raise ValueError(f"Expected one video stream in {path}")
    stream = video[0]
    info = MediaInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=_rate(stream["avg_frame_rate"]),
        num_frames=int(stream.get("nb_read_frames") or stream["nb_frames"]),
        codec=str(stream["codec_name"]),
        pixel_format=str(stream["pix_fmt"]),
        audio_streams=len(audio),
    )
    if (
        info.width != WIDTH
        or info.height != HEIGHT
        or abs(info.fps - FPS) > 1e-6
        or info.num_frames != NUM_FRAMES
        or info.codec != "h264"
        or info.pixel_format != "yuv420p"
        or info.audio_streams != 0
    ):
        raise ValueError(f"Unexpected media profile for {path}: {info}")
    return info


def _ffmpeg_command(path: Path) -> list[str]:
    return [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "20",
        "-keyint_min",
        "20",
        "-sc_threshold",
        "0",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(path),
    ]


def encode_pair(
    input_path: Path,
    target_path: Path,
    pairs: Iterable[tuple[np.ndarray, np.ndarray]],
) -> None:
    processes = [
        subprocess.Popen(
            _ffmpeg_command(path),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        for path in (input_path, target_path)
    ]
    count = 0
    write_error: BaseException | None = None
    try:
        for input_frame, target_frame in pairs:
            if input_frame.shape != (HEIGHT, WIDTH, 3) or target_frame.shape != (
                HEIGHT,
                WIDTH,
                3,
            ):
                raise ValueError("Renderer returned an unexpected frame shape")
            if input_frame.dtype != np.uint8 or target_frame.dtype != np.uint8:
                raise ValueError("Renderer must return uint8 frames")
            assert processes[0].stdin is not None and processes[1].stdin is not None
            processes[0].stdin.write(input_frame.tobytes(order="C"))
            processes[1].stdin.write(target_frame.tobytes(order="C"))
            count += 1
    except BaseException as error:
        write_error = error
    finally:
        for process in processes:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
    errors: list[str] = []
    for process in processes:
        stderr = (
            process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
        )
        return_code = process.wait()
        if return_code != 0:
            errors.append(stderr.strip() or f"ffmpeg exited {return_code}")
    if errors:
        raise RuntimeError("; ".join(errors)) from write_error
    if write_error is not None:
        raise write_error
    if count != NUM_FRAMES:
        raise ValueError(f"Expected {NUM_FRAMES} frames, encoded {count}")


def decoded_frames(path: Path) -> Iterator[np.ndarray]:
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    frame_bytes = WIDTH * HEIGHT * 3
    count = 0
    while True:
        payload = process.stdout.read(frame_bytes)
        if not payload:
            break
        if len(payload) != frame_bytes:
            process.kill()
            raise ValueError(f"Truncated decoded frame from {path}")
        yield np.frombuffer(payload, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
        count += 1
    stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(stderr.strip() or f"ffmpeg decode exited {return_code}")
    if count != NUM_FRAMES:
        raise ValueError(f"Decoded {count} frames from {path}, expected {NUM_FRAMES}")
