"""Deterministic image-sequence encoding and decoded relationship audit."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from .config import FPS


def command(arguments: list[str], *, timeout: int = 300) -> bytes:
    return subprocess.run(arguments, check=True, capture_output=True, timeout=timeout).stdout


def image_geometry(path: str | Path) -> tuple[int, int]:
    result = json.loads(command([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height", "-of", "json", str(path),
    ]))
    streams = result.get("streams", [])
    if len(streams) != 1:
        raise ValueError("source JPEG has no unique image stream")
    return int(streams[0]["width"]), int(streams[0]["height"])


def _encode(frame_dir: Path, destination: Path) -> None:
    command([
        "ffmpeg", "-v", "error", "-xerror", "-framerate", str(FPS),
        "-start_number", "0", "-i", str(frame_dir / "frame_%06d.jpg"),
        "-map", "0:v:0", "-an", "-map_metadata", "-1",
        "-vf", "scale=in_range=pc:out_range=tv,pad=ceil(iw/2)*2:ceil(ih/2)*2:color=black,format=yuv420p",
        "-c:v", "libx264", "-preset", "medium", "-qp", "18",
        "-g", "1", "-keyint_min", "1", "-sc_threshold", "0", "-bf", "0",
        "-color_range", "tv", "-threads", "1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
        "-movflags", "+faststart", str(destination),
    ])


def encode_pair(frames: list[bytes], gap_start: int, gap_end: int, scratch: Path) -> tuple[Path, Path]:
    target_frames = scratch / "target_frames"
    input_frames = scratch / "input_frames"
    target_frames.mkdir(); input_frames.mkdir()
    first = target_frames / "frame_000000.jpg"
    first.write_bytes(frames[0])
    width, height = image_geometry(first)
    gray = scratch / "neutral_gray.jpg"
    command([
        "ffmpeg", "-v", "error", "-xerror", "-f", "lavfi", "-i",
        f"color=c=gray:s={width}x{height}", "-frames:v", "1", "-q:v", "2",
        "-map_metadata", "-1", str(gray),
    ])
    gray_bytes = gray.read_bytes()
    for index, payload in enumerate(frames):
        target = target_frames / f"frame_{index:06d}.jpg"
        if index != 0:
            target.write_bytes(payload)
        (input_frames / f"frame_{index:06d}.jpg").write_bytes(
            gray_bytes if gap_start <= index < gap_end else payload
        )
    input_video = scratch / "input_video.mp4"
    target_video = scratch / "target_video.mp4"
    _encode(input_frames, input_video)
    _encode(target_frames, target_video)
    return input_video, target_video


def probe(path: str | Path) -> dict:
    result = json.loads(command([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,codec_name,pix_fmt",
        "-of", "json", str(path),
    ]))
    streams = result.get("streams", [])
    if len(streams) != 1:
        raise ValueError("video must have one video stream")
    stream = streams[0]
    hashes_text = command([
        "ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
        "-an", "-f", "framemd5", "-",
    ]).decode("utf-8")
    hashes = [
        line.rsplit(",", 1)[-1].strip()
        for line in hashes_text.splitlines() if line and not line.startswith("#")
    ]
    frame_count = int(stream["nb_read_frames"])
    if frame_count != len(hashes):
        raise ValueError("ffprobe/framemd5 frame-count mismatch")
    return {
        "width": int(stream["width"]), "height": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])), "num_frames": frame_count,
        "codec": stream["codec_name"], "pixel_format": stream["pix_fmt"],
        "frame_hashes": hashes,
    }


def audit_pair(input_video: Path, target_video: Path, gap_start: int, gap_end: int) -> dict:
    source = probe(input_video)
    target = probe(target_video)
    structural = ("width", "height", "fps", "num_frames", "codec", "pixel_format")
    if any(source[key] != target[key] for key in structural):
        raise ValueError("Input/Target media structure mismatch")
    if source["codec"] != "h264" or source["pixel_format"] != "yuv420p":
        raise ValueError("presentation codec must be browser-compatible H.264 yuv420p")
    if source["fps"] != FPS:
        raise ValueError("presentation fps drift")
    count = source["num_frames"]
    if not (0 < gap_start < gap_end < count):
        raise ValueError("invalid gap bounds")
    outside = list(range(0, gap_start)) + list(range(gap_end, count))
    if any(source["frame_hashes"][i] != target["frame_hashes"][i] for i in outside):
        raise ValueError("decoded non-gap frame changed")
    input_gap = source["frame_hashes"][gap_start:gap_end]
    target_gap = target["frame_hashes"][gap_start:gap_end]
    if len(set(input_gap)) != 1:
        raise ValueError("Input gap is not a fixed neutral-gray sequence")
    if len(set(target_gap)) < 2:
        raise ValueError("Target gap has no visible temporal change")
    if any(a == b for a, b in zip(input_gap, target_gap)):
        raise ValueError("a missing Input frame equals its Target frame")
    return {
        "width": source["width"], "height": source["height"], "fps": source["fps"],
        "num_frames": count, "gap_start_frame": gap_start,
        "gap_end_frame_exclusive": gap_end, "gap_frame_count": gap_end - gap_start,
        "outside_gap_equal_frames": len(outside), "outside_gap_all_equal": True,
        "input_gap_unique_decoded_frames": len(set(input_gap)),
        "target_gap_unique_decoded_frames": len(set(target_gap)),
        "all_gap_frames_differ": True,
    }


def copy_video(source: Path, destination: Path) -> None:
    with source.open("rb") as src, destination.open("xb") as dst:
        shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
