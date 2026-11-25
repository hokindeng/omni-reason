#!/usr/bin/env python3
"""Materialize only selected ChronoMagic source frames and videos for Task 37 Raw ingest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image


FRAME_BYTES = 512 * 288 * 3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-audit", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.window_audit.read_text())
    selected = [row for row in audit["windows"] if row["automatic_pass"]]
    by_video: dict[str, list[int]] = {}
    starts_by_video: dict[str, list[int]] = {}
    filenames: dict[str, str] = {}
    for row in selected:
        filenames[row["video_id"]] = row["filename"]
        by_video.setdefault(row["video_id"], []).extend(range(row["start_frame"], row["start_frame"] + 48))
        starts_by_video.setdefault(row["video_id"], []).append(row["start_frame"])
    manifest = []
    for video_id in sorted(by_video):
        ordinals = sorted(set(by_video[video_id]))
        if len(ordinals) != len(by_video[video_id]):
            raise ValueError(f"selected windows reuse frames: {video_id}")
        source = args.video_root / filenames[video_id]
        video_target = args.output_root / "chronomagic-cc-by-4-v1" / "videos" / source.name
        frame_root = args.output_root / "chronomagic-cc-by-4-v1" / "frames" / video_id
        video_target.parent.mkdir(parents=True, exist_ok=True)
        frame_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, video_target)
        ordinal_set = set(ordinals)
        process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(source), "-an", "-vf", "scale=512:288",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE,
        )
        assert process.stdout is not None
        written = []
        ordinal = 0
        while True:
            frame = process.stdout.read(FRAME_BYTES)
            if not frame:
                break
            if len(frame) != FRAME_BYTES:
                raise ValueError(f"partial decoded frame: {video_id}:{ordinal}")
            if ordinal in ordinal_set:
                destination = frame_root / f"frame_{ordinal:09d}.png"
                Image.frombytes("RGB", (512, 288), frame).save(destination, compress_level=6)
                written.append(ordinal)
            ordinal += 1
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, process.args)
        if written != ordinals:
            raise ValueError(f"frame extraction count mismatch: {video_id}")
        manifest.append({"video_id": video_id, "filename": source.name, "ordinals": ordinals})
    (args.output_root / "chronomagic-cc-by-4-v1" / "materialization-manifest.json").write_text(
        json.dumps({"schema_version": "task37-chronomagic-materialization/1.0.0", "sources": manifest}, indent=2) + "\n"
    )
    print(json.dumps({"source_count": len(by_video), "frame_count": sum(map(len, by_video.values()))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
