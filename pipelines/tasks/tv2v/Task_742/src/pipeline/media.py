from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

from .config import FPS, HEIGHT, NUM_FRAMES, WIDTH


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _binary(name: str) -> str:
    return os.environ.get("TASK742_" + name.upper(), name)


def probe(path: Path) -> dict:
    raw = subprocess.check_output([
        _binary("ffprobe"), "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration",
        "-show_entries", "format=duration", "-of", "json", str(path),
    ])
    payload = json.loads(raw)
    if len(payload.get("streams", [])) != 1:
        raise ValueError("exactly one video stream is required")
    stream = payload["streams"][0]
    return {
        "codec": stream.get("codec_name"), "pixel_format": stream.get("pix_fmt"),
        "width": int(stream["width"]), "height": int(stream["height"]),
        "rate": stream.get("avg_frame_rate"), "declared_rate": stream.get("r_frame_rate"),
        "num_frames": int(stream["nb_read_frames"]),
        "duration": float(payload.get("format", {}).get("duration", stream.get("duration", 0))),
    }


def require_source_pair(rgb: Path, depth: Path) -> tuple[dict, dict]:
    rgb_info, depth_info = probe(rgb), probe(depth)
    expected = (WIDTH, HEIGHT, NUM_FRAMES)
    if (rgb_info["width"], rgb_info["height"], rgb_info["num_frames"]) != expected:
        raise ValueError("RGB geometry/frame contract mismatch")
    if (depth_info["width"], depth_info["height"], depth_info["num_frames"]) != expected:
        raise ValueError("depth geometry/frame contract mismatch")
    if rgb_info["codec"] != "h264" or rgb_info["rate"] != "15/1":
        raise ValueError("RGB must be publisher H.264 at 15 fps")
    if depth_info["codec"] != "ffv1" or depth_info["pixel_format"] != "gray16le":
        raise ValueError("depth must be publisher FFV1 gray16le")
    if depth_info["rate"] != "30/1":
        raise ValueError("checked release expects depth container metadata at 30 fps")
    for path in (rgb, depth):
        subprocess.run([_binary("ffmpeg"), "-v", "error", "-i", str(path), "-f", "null", "-"], check=True)
    return rgb_info, depth_info


def render_depth(source: Path, target: Path) -> dict:
    subprocess.run([
        _binary("ffmpeg"), "-v", "error", "-y", "-i", str(source),
        "-vf", "format=gray,setpts=N/(15*TB)", "-r", str(FPS), "-frames:v", str(NUM_FRAMES),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-threads", "1", "-movflags", "+faststart", str(target),
    ], check=True)
    observed = probe(target)
    if (observed["width"], observed["height"], observed["num_frames"], observed["rate"]) != (WIDTH, HEIGHT, NUM_FRAMES, "15/1"):
        raise ValueError("rendered target timing/geometry mismatch")
    return observed
