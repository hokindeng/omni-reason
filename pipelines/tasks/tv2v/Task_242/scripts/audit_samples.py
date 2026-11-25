#!/usr/bin/env python3
"""Audit canonical Task 242 output directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sample import validate_sample
from src.pipeline.config import (
    DATASET_NAME,
    ECHO_THRESHOLD,
    INPUT_FRAMES,
    PROMPT,
    S3_DATA_PREFIX,
    TARGET_FRAMES,
    TASK,
    WINDOWS,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    directories = sorted(path for path in args.samples.iterdir() if path.is_dir())
    split_counts: dict[str, int] = {}
    fingerprints: set[str] = set()
    for directory in directories:
        metadata = validate_sample(directory, args.expected_commit, directory.name)
        if metadata["task"] != TASK or metadata["source"]["dataset"] != DATASET_NAME:
            raise ValueError(f"wrong Task/source identity: {directory.name}")
        if not metadata["source"]["uri"].startswith(f"{S3_DATA_PREFIX}/vil/"):
            raise ValueError(f"wrong source URI: {directory.name}")
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"wrong Prompt: {directory.name}")
        if metadata["media"]["input"]["num_frames"] != INPUT_FRAMES:
            raise ValueError(f"wrong Input frame count: {directory.name}")
        if metadata["media"]["target"]["num_frames"] != TARGET_FRAMES:
            raise ValueError(f"wrong Target frame count: {directory.name}")
        optional = metadata["optional"]
        window_index = optional.get("window_index")
        if not isinstance(window_index, int) or not 0 <= window_index < len(WINDOWS):
            raise ValueError(f"wrong window index: {directory.name}")
        x0, x1, y0, y1 = WINDOWS[window_index]
        if optional.get("input_frame_indices") != list(range(x0, x1)):
            raise ValueError(f"wrong Input indices: {directory.name}")
        if optional.get("target_frame_indices") != list(range(y0, y1)):
            raise ValueError(f"wrong Target indices: {directory.name}")
        if min(
            optional.get("input_max_encoded_vil", -1),
            optional.get("target_max_encoded_vil", -1),
        ) < ECHO_THRESHOLD:
            raise ValueError(f"no valid echo: {directory.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate sample fingerprint: {directory.name}")
        fingerprints.add(fingerprint)
        split = metadata["source"]["split"]
        split_counts[split] = split_counts.get(split, 0) + 1
    if not directories:
        raise ValueError("sample set is empty")
    print(
        json.dumps(
            {"sample_count": len(directories), "split_counts": split_counts, "valid": True},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
