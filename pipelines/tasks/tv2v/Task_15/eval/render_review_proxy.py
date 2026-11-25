#!/usr/bin/env python3
"""Render a deterministic, no-overwrite pixelated media-review proxy."""

from __future__ import annotations

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def _probe(path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream in {path}")
    stream = streams[0]
    required = ("width", "height", "r_frame_rate", "nb_frames")
    if any(key not in stream for key in required):
        raise ValueError(f"Incomplete video facts for {path}: {stream}")
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": Fraction(str(stream["r_frame_rate"])),
        "num_frames": int(stream["nb_frames"]),
    }


def render_proxy(source: Path, destination: Path, grid_width: int) -> None:
    if not source.is_file() or source.stat().st_size <= 0:
        raise ValueError(f"Source video is missing or empty: {source}")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite review proxy: {destination}")
    if grid_width < 16 or grid_width > 192:
        raise ValueError("--grid-width must be between 16 and 192 pixels")

    source_facts = _probe(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    grid_height = max(
        2,
        round(
            grid_width
            * int(source_facts["height"])
            / int(source_facts["width"])
            / 2
        )
        * 2,
    )
    video_filter = (
        f"scale={grid_width}:{grid_height}:flags=area,"
        f"scale={source_facts['width']}:{source_facts['height']}:flags=neighbor"
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map_metadata",
        "-1",
        "-an",
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-threads",
        "1",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        subprocess.run(command, check=True)
        proxy_facts = _probe(destination)
        if proxy_facts != source_facts:
            raise ValueError(
                "Review proxy changed required media facts: "
                f"source={source_facts}, proxy={proxy_facts}"
            )
    except Exception:
        destination.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render a pixelated Task 15 public-review proxy"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument(
        "--grid-width",
        type=int,
        required=True,
        help="Use 32 for privacy strata and at most 160 otherwise",
    )
    args = parser.parse_args()
    render_proxy(args.source, args.destination, args.grid_width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
