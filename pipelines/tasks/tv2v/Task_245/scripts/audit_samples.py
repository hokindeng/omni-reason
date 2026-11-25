#!/usr/bin/env python3
"""Audit canonical Task 245 output directories."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sample import validate_sample
from src.pipeline.config import (
    DATASET_NAME,
    FPS,
    HEIGHT,
    PROMPT,
    S3_RAW_PREFIX,
    TASK,
    TIME_FRAMES,
    WIDTH,
)


def assert_no_audio(path: Path) -> None:
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    if result.returncode == 0:
        raise ValueError(f"audio stream is not allowed: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    directories = sorted(path for path in args.samples.iterdir() if path.is_dir())
    if not directories:
        raise ValueError("sample set is empty")
    splits: dict[str, int] = {}
    fingerprints: set[str] = set()
    logical_ids: set[str] = set()
    for directory in directories:
        metadata = validate_sample(directory, args.expected_commit, directory.name)
        if metadata["task"] != TASK or metadata["source"]["dataset"] != DATASET_NAME:
            raise ValueError(f"wrong Task/source identity: {directory.name}")
        if not metadata["source"]["uri"].startswith(f"{S3_RAW_PREFIX}/trajectories/"):
            raise ValueError(f"wrong source URI: {directory.name}")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"wrong Prompt: {directory.name}")
        for role in ("input", "target"):
            media = metadata["media"][role]
            if (
                media["num_frames"] != TIME_FRAMES
                or media["width"] != WIDTH
                or media["height"] != HEIGHT
                or abs(float(media["fps"]) - FPS) > 1e-9
            ):
                raise ValueError(f"wrong {role} media contract: {directory.name}")
            assert_no_audio(directory / media["file"])
        optional = metadata["optional"]
        if optional.get("vorticity_formula") != (
            "omega=curl(u), second-order central interior and "
            "second-order one-sided open-boundary differences"
        ):
            raise ValueError(f"wrong vorticity formula: {directory.name}")
        logical_id = metadata["source"]["sample_id"]
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if logical_id in logical_ids or fingerprint in fingerprints:
            raise ValueError(f"duplicate identity: {directory.name}")
        logical_ids.add(logical_id)
        fingerprints.add(fingerprint)
        split = metadata["source"]["split"]
        splits[split] = splits.get(split, 0) + 1
    print(
        json.dumps(
            {
                "sample_count": len(directories),
                "split_counts": splits,
                "valid": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
