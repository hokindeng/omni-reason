#!/usr/bin/env python3
"""Audit Task 556 four-file, timing, and visible-mask invariants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample  # noqa: E402
from src.pipeline import config  # noqa: E402


def frames(path: Path):
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    width, height = metadata["size"]
    for frame in reader:
        yield np.frombuffer(frame, dtype=np.uint8).reshape((height, width, 3))


def audit(sample_dir: Path, commit: str) -> dict[str, object]:
    metadata = validate_sample(sample_dir, commit, sample_dir.name)
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != config.PROMPT + "\n":
        raise ValueError(f"Prompt differs: {sample_dir.name}")
    optional = metadata["optional"]
    if optional["render_policy"] != "exact-publisher-rle-mask-stable-identity-color-no-text":
        raise ValueError("render policy differs")
    expected = set(optional["annotated_frame_indices"])
    if not expected:
        raise ValueError("publisher annotation has no visible mask")
    changed = set()
    count = 0
    for count, (left, right) in enumerate(
        zip(frames(sample_dir / "input_video.mp4"), frames(sample_dir / "target_video.mp4")),
        start=1,
    ):
        if np.mean(np.abs(left.astype(np.int16) - right.astype(np.int16))) > 0.1:
            changed.add(count - 1)
    if count != metadata["media"]["input"]["num_frames"]:
        raise ValueError("decoded frame count differs")
    if not changed.intersection(expected):
        raise ValueError("Target does not visibly render publisher masks")
    return {"sample_id": sample_dir.name, "frames": count, "publisher_annotated_frames": len(expected), "visibly_changed_frames": len(changed)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [audit(path, args.pipeline_commit) for path in sorted(args.samples_root.iterdir()) if path.is_dir()]
    report = {"schema_version": "task556-safari-sample-audit/1", "sample_count": len(rows), "samples": rows}
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
