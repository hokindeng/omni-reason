from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames,nb_frames",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/")
    fps = float(numerator) / float(denominator)
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 6),
        "num_frames": int(frames),
    }


def render_pair(
    source: Path,
    input_path: Path,
    target_path: Path,
    *,
    width: int,
    height: int,
    fps: int,
    frames: int,
    width_ratio: float,
    height_ratio: float,
    x_anchor: float,
    y_anchor: float,
    start_seconds: float = 0.0,
) -> dict[str, int]:
    if not (0 < width_ratio <= 1 and 0 < height_ratio <= 1):
        raise ValueError("crop ratios must be in (0, 1]")
    if not (0 <= x_anchor <= 1 and 0 <= y_anchor <= 1):
        raise ValueError("crop anchors must be in [0, 1]")
    base = (
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1"
    )
    run([
        "ffmpeg", "-y", "-v", "error", "-ss", str(start_seconds), "-i", str(source), "-an",
        "-vf", base, "-frames:v", str(frames), "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target_path),
    ])
    crop_w = max(2, int(width * width_ratio) // 2 * 2)
    crop_h = max(2, int(height * height_ratio) // 2 * 2)
    x = int((width - crop_w) * x_anchor) // 2 * 2
    y = int((height - crop_h) * y_anchor) // 2 * 2
    boxes: list[str] = []
    for box_x, box_y, box_w, box_h in (
        (0, 0, width, y),
        (0, y + crop_h, width, height - y - crop_h),
        (0, y, x, crop_h),
        (x + crop_w, y, width - x - crop_w, crop_h),
    ):
        if box_w > 0 and box_h > 0:
            boxes.append(
                f"drawbox=x={box_x}:y={box_y}:w={box_w}:h={box_h}:color=black:t=fill"
            )
    mask_filter = ",".join([base, *boxes])
    run([
        "ffmpeg", "-y", "-v", "error", "-ss", str(start_seconds), "-i", str(source), "-an",
        "-vf", mask_filter, "-frames:v", str(frames), "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(input_path),
    ])
    return {"x": x, "y": y, "width": crop_w, "height": crop_h}
