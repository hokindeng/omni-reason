#!/usr/bin/env python3
"""Render the exact Task 47 browser-safe log-depth TURBO review proxy."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.codec import FfmpegWriter, probe_video


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metadata = json.loads(args.metadata.read_text())
    media = metadata["media"]["target"]
    optional = metadata["optional"]
    width = int(media["width"])
    height = int(media["height"])
    fps = float(media["fps"])
    expected_frames = int(media["num_frames"])
    minimum = int(optional["minimum_valid_depth_mm"])
    maximum = int(optional["maximum_valid_depth_mm"])
    if minimum < 1 or maximum < minimum:
        raise ValueError("metadata has no valid positive depth range")

    decoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(args.target),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    if decoder.stdout is None:
        raise RuntimeError("ffmpeg decoder has no stdout")
    writer = FfmpegWriter(args.output, width, height, fps, target=False)
    frame_bytes = width * height * 3
    count = 0
    log_minimum = np.log(float(minimum))
    log_span = np.log(float(maximum)) - log_minimum
    try:
        while payload := decoder.stdout.read(frame_bytes):
            if len(payload) != frame_bytes:
                raise ValueError("canonical Target ended with a partial RGB frame")
            rgb = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
            depth = (
                (rgb[..., 0].astype(np.uint32) << 16)
                | (rgb[..., 1].astype(np.uint32) << 8)
                | rgb[..., 2].astype(np.uint32)
            )
            valid = depth > 0
            normalized = np.zeros((height, width), dtype=np.uint8)
            if log_span > 0 and np.any(valid):
                values = (
                    (np.log(depth[valid].astype(np.float64)) - log_minimum)
                    / log_span
                )
                normalized[valid] = np.rint(
                    np.clip(values, 0.0, 1.0) * 255.0
                ).astype(np.uint8)
            bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
            bgr[~valid] = 0
            writer.write(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            count += 1
    finally:
        decoder.stdout.close()
        return_code = decoder.wait()
        writer.close()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg Target decoder exited {return_code}")
    if count != expected_frames:
        raise ValueError(f"rendered {count} proxy frames, expected {expected_frames}")
    probe = probe_video(args.output)
    if (
        probe.get("codec_name") != "h264"
        or probe.get("profile") != "High"
        or probe.get("pix_fmt") != "yuv420p"
    ):
        raise ValueError(f"proxy is not browser-safe H.264/yuv420p: {probe}")
    print(f"done: rendered {count} frame(s) to {args.output}")


if __name__ == "__main__":
    main()
