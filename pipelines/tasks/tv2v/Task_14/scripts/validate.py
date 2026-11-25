#!/usr/bin/env python3
"""Independent structural and compression-aware checks for Task 14 samples."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import PipelineConfig, validate_ball_tracking_sample


def validate_frame_pixels(
    input_pixels: Image.Image,
    target_pixels: Image.Image,
    point: dict[str, object],
    config: PipelineConfig,
    frame_index: int,
) -> None:
    outside_total = outside_count = ring_red = ring_count = 0
    x = float(point.get("x_output", -1000)); y = float(point.get("y_output", -1000))
    for py in range(config.output_height):
        for px in range(config.output_width):
            distance = math.hypot(px - x, py - y)
            source_rgb, target_rgb = input_pixels.getpixel((px, py)), target_pixels.getpixel((px, py))
            if distance > config.circle_radius + 6:
                outside_total += sum(abs(a - b) for a, b in zip(source_rgb, target_rgb)) / 3
                outside_count += 1
            if config.circle_radius - 4 <= distance <= config.circle_radius + 4:
                ring_count += 1
                if target_rgb[0] - target_rgb[1] >= 55 and target_rgb[0] - target_rgb[2] >= 25:
                    ring_red += 1
    if outside_total / max(outside_count, 1) > 4.0:
        raise ValueError(f"frame {frame_index} changes too much outside the marker region")
    if point["visibility"] in {1, 2, 3} and ring_red / max(ring_count, 1) < 0.12:
        raise ValueError(f"frame {frame_index} lacks a red ring at the declared center")


def decode(video: Path, destination: Path) -> list[Path]:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), str(destination / "%06d.png")],
        check=True,
    )
    return sorted(destination.glob("*.png"))


def validate_pixels(sample: Path, config: PipelineConfig) -> None:
    metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
    track = metadata["optional"]["track"]
    with tempfile.TemporaryDirectory(prefix="task14-eval-") as temporary:
        root = Path(temporary)
        input_root, target_root = root / "input", root / "target"
        input_root.mkdir(); target_root.mkdir()
        inputs = decode(sample / "input_video.mp4", input_root)
        targets = decode(sample / "target_video.mp4", target_root)
        if len(inputs) != len(targets) or len(inputs) != len(track):
            raise ValueError("decoded frame counts do not match metadata")
        for index, (input_path, target_path, point) in enumerate(zip(inputs, targets, track), start=1):
            input_pixels = Image.open(input_path).convert("RGB")
            target_pixels = Image.open(target_path).convert("RGB")
            validate_frame_pixels(input_pixels, target_pixels, point, config, index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample_root", type=Path)
    args = parser.parse_args()
    samples = sorted(path for path in args.sample_root.iterdir() if path.is_dir())
    if not samples:
        raise SystemExit("no sample directories found")
    for sample in samples:
        validate_ball_tracking_sample(sample)
        validate_pixels(sample, PipelineConfig())
        print(f"PASS {sample.name}")


if __name__ == "__main__":
    main()
