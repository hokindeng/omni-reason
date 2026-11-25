#!/usr/bin/env python3
"""Decode and audit Task 360 generated Input/Target pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

WIDTH = 512
HEIGHT = 512
FRAME_BYTES = WIDTH * HEIGHT * 3
SIGNIFICANT_CHANNEL_DELTA = 24


def decode(path: Path) -> np.ndarray:
    payload = subprocess.run(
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
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    if len(payload) % FRAME_BYTES:
        raise ValueError(f"decoded byte count is not frame aligned: {path}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)


def decoded_color_counts(pixels: np.ndarray) -> tuple[int, int]:
    values = pixels.astype(np.int16)
    red, green, blue = values[:, 0], values[:, 1], values[:, 2]
    green_count = np.count_nonzero(
        (green >= 170) & (green >= red + 100) & (green >= blue + 80)
    )
    red_count = np.count_nonzero(
        (red >= 170) & (red >= green + 100) & (red >= blue + 100)
    )
    return int(green_count), int(red_count)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for sample in sorted(path for path in args.sample_root.iterdir() if path.is_dir()):
        metadata = json.loads((sample / "metadata.json").read_text())
        input_frames = decode(sample / "input_video.mp4")
        target_frames = decode(sample / "target_video.mp4")
        if input_frames.shape != target_frames.shape:
            raise ValueError(f"decoded shape mismatch: {sample.name}")
        channel_delta = np.abs(
            input_frames.astype(np.int16) - target_frames.astype(np.int16)
        )
        changed = np.max(channel_delta, axis=3) >= SIGNIFICANT_CHANNEL_DELTA
        changed_per_frame = changed.sum(axis=(1, 2))
        events = metadata["optional"]["events"]
        first_possible = min(
            event["transition_index"] + (event["kind"] == "demolition")
            for event in events
        )
        if np.any(changed_per_frame[:first_possible]):
            raise ValueError(f"overlay appears before any event: {sample.name}")
        if not np.any(changed_per_frame[first_possible:]):
            raise ValueError(f"no post-event overlay: {sample.name}")
        if int(changed_per_frame.max()) > WIDTH * HEIGHT * 0.20:
            raise ValueError(f"overlay is excessively dense: {sample.name}")
        changed_target_pixels = target_frames[changed]
        green, red = decoded_color_counts(changed_target_pixels)
        counts = metadata["optional"]["event_counts"]
        if counts["construction"] and green == 0:
            raise ValueError(f"construction sample has no green pixels: {sample.name}")
        if counts["demolition"] and red == 0:
            raise ValueError(f"demolition sample has no red pixels: {sample.name}")
        records.append(
            {
                "sample_id": sample.name,
                "frame_count": int(input_frames.shape[0]),
                "changed_pixels_per_frame": changed_per_frame.astype(int).tolist(),
                "max_changed_pixel_fraction": round(
                    float(changed_per_frame.max() / (WIDTH * HEIGHT)), 8
                ),
                "near_green_changed_pixels": green,
                "near_red_changed_pixels": red,
                "input_sha256": hashlib.sha256(
                    (sample / "input_video.mp4").read_bytes()
                ).hexdigest(),
                "target_sha256": hashlib.sha256(
                    (sample / "target_video.mp4").read_bytes()
                ).hexdigest(),
                "valid": True,
            }
        )
    if not records:
        raise ValueError("sample root is empty")
    report = {
        "schema_version": "task-360-decoded-media-audit/1",
        "sample_count": len(records),
        "records": records,
        "valid": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "schema_version": report["schema_version"],
                "sample_count": report["sample_count"],
                "max_changed_pixel_fraction": max(
                    record["max_changed_pixel_fraction"] for record in records
                ),
                "valid": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
