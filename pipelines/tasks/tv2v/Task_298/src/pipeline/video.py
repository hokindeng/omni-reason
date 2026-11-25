from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

from .models import MediaProbe


def _run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True,
                          capture_output=capture, encoding="utf-8")


def probe_video(path: Path) -> MediaProbe:
    result = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ], capture=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError("source_video_requires_one_video_stream")
    stream = streams[0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    frames = int(stream["nb_frames"])
    duration = float(stream.get("duration") or frames / fps)
    if fps <= 0 or frames <= 0:
        raise ValueError("invalid_video_probe")
    return MediaProbe(width=int(stream["width"]), height=int(stream["height"]),
                      fps=fps, num_frames=frames, duration=duration)


def split_video(source: Path, split_frame: int, num_frames: int, fps: float,
                input_path: Path, target_path: Path) -> None:
    if not 0 < split_frame < num_frames:
        raise ValueError("split must be inside source frame range")
    if fps <= 0:
        raise ValueError("fps must be positive")
    rate = f"{fps:.12g}"
    for start, end, path in (
        (0, split_frame, input_path),
        (split_frame, num_frames, target_path),
    ):
        frames = end - start
        graph = (
            f"trim=start_frame={start}:end_frame={end},"
            f"setpts=N/{rate}/TB,tpad=stop_mode=clone:stop_duration=1"
        )
        _run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-vf", graph, "-r", rate,
            "-frames:v", str(frames), "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ])


def full_decode(path: Path) -> None:
    _run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"])


def unique_frame_hashes(path: Path) -> int:
    result = _run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-vf", "scale=64:36,format=gray", "-f", "framemd5", "-",
    ], capture=True)
    hashes = {line.rsplit(",", 1)[-1].strip() for line in result.stdout.splitlines()
              if line and not line.startswith("#") and "," in line}
    return len(hashes)
