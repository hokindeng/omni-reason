#!/usr/bin/env python3
"""Audit canonical packages and Task_552's visual answer contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from core.base import validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CONTENT_HEIGHT,
    FILES,
    FPS,
    HEIGHT,
    NUM_FRAMES,
    TASK_ID,
    WIDTH,
)
from src.pipeline.render import answer_box, target_frame  # noqa: E402


def decode(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
        if (
            len(frames) != NUM_FRAMES
            or int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) != WIDTH
            or int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) != HEIGHT
            or abs(capture.get(cv2.CAP_PROP_FPS) - FPS) > 0.01
        ):
            raise ValueError(f"noncanonical media: {path}")
    finally:
        capture.release()
    return frames


def answer_green_mask(frame: np.ndarray) -> np.ndarray:
    """Return green answer pixels while ignoring natural greens in the scene."""
    blue, green, red = cv2.split(frame)
    observed_green = (
        (green > 150)
        & (green.astype(np.int16) - red.astype(np.int16) > 60)
        & (green.astype(np.int16) - blue.astype(np.int16) > 40)
    )
    observed_green[:CONTENT_HEIGHT] = False
    return observed_green


def audit_sample(path: Path, commit: str) -> dict:
    if path.is_symlink() or {item.name for item in path.iterdir()} != FILES:
        raise ValueError(f"noncanonical four-file package: {path}")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata, sample_id=path.name, expected_commit=commit, require_1_2=True
    )
    if metadata["task"]["id"] != TASK_ID:
        raise ValueError("wrong task identity")
    input_frames = decode(path / "input_video.mp4")
    target_frames = decode(path / "target_video.mp4")
    correct = metadata["optional"]["correct_option_index"]
    empty = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    ideal_frame = target_frame(empty, correct)
    ideal_green = (
        (ideal_frame[:, :, 1] > 150)
        & (ideal_frame[:, :, 1].astype(np.int16) - ideal_frame[:, :, 2] > 60)
        & (ideal_frame[:, :, 1].astype(np.int16) - ideal_frame[:, :, 0] > 40)
    )
    allowed = cv2.dilate(ideal_green.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    x1, y1, x2, y2 = answer_box(correct)
    changed = np.zeros((HEIGHT, WIDTH), dtype=bool)
    changed[max(0, y1 - 14) : min(HEIGHT, y2 + 15), max(0, x1 - 14) : min(WIDTH, x2 + 15)] = True
    for input_frame_value, target_frame_value in zip(input_frames, target_frames):
        observed_green = answer_green_mask(target_frame_value)
        intersection = np.count_nonzero(observed_green & allowed)
        union = np.count_nonzero(observed_green | ideal_green)
        if union == 0 or intersection / union < 0.72 or np.any(observed_green & ~allowed):
            raise ValueError("target lacks the stable green outline at the correct card")
        difference = np.abs(
            target_frame_value.astype(np.int16) - input_frame_value.astype(np.int16)
        )[~changed]
        if (
            float(np.mean(difference)) > 1.5
            or float(np.percentile(difference, 99)) > 8
            or float(np.percentile(difference, 99.9)) > 20
        ):
            raise ValueError("target changes content outside the answer outline")
    reference_panel = input_frames[0][CONTENT_HEIGHT:]
    for frame in input_frames[1:]:
        difference = np.abs(
            frame[CONTENT_HEIGHT:].astype(np.int16)
            - reference_panel.astype(np.int16)
        )
        # H.264 CRF encoding introduces small, frame-dependent ringing around
        # static text and the moving-scene boundary. Bound its distribution so
        # a real panel or label change still fails the audit.
        if (
            float(np.mean(difference)) > 1.5
            or float(np.percentile(difference, 99)) > 6
            or float(np.percentile(difference, 99.9)) > 10
        ):
            raise ValueError("input option panel changes over time")
    if (
        not metadata["optional"]["source_frame_ids"]
        or len(set(metadata["optional"]["source_frame_ids"])) != NUM_FRAMES
    ):
        raise ValueError("metadata does not prove 80 distinct source frames")
    if len(set(metadata["optional"]["source_frame_timestamps"])) != NUM_FRAMES:
        raise ValueError("metadata source timestamps are duplicated")
    return {
        "sample_id": path.name,
        "option_design": metadata["optional"]["option_design"],
        "correct_index": correct,
        "city": metadata["optional"]["city"],
        "country": metadata["optional"]["country"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--gate-b", action="store_true")
    args = parser.parse_args()
    samples = sorted(path for path in args.output.iterdir() if path.is_dir())
    records = [audit_sample(path, args.commit) for path in samples]
    if args.gate_b:
        if len(records) != 8:
            raise ValueError("Gate B audit requires exactly eight samples")
        if any(row["option_design"] != "mixed_difficulty" for row in records):
            raise ValueError("Gate B must use the mixed-difficulty option design")
        if any(
            [row["correct_index"] for row in records].count(index) != 2
            for index in range(4)
        ):
            raise ValueError("Gate B answer positions are not exactly balanced")
    print(
        json.dumps(
            {"status": "PASS", "sample_count": len(records), "samples": records},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
