#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core import validate_sample  # noqa: E402
from src.pipeline.config import PROMPT  # noqa: E402


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_metrics(path: Path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) != 40:
        raise ValueError(f"decode count {len(frames)} != 40: {path}")
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
    temporal = [float(cv2.absdiff(a, b).mean() / 255.0) for a, b in zip(gray, gray[1:])]
    return {
        "decoded_frames": len(frames),
        "first_last_mean_absdiff": float(cv2.absdiff(gray[0], gray[-1]).mean() / 255.0),
        "mean_adjacent_absdiff": float(np.mean(temporal)),
        "max_adjacent_absdiff": float(np.max(temporal)),
        "active_pixel_fraction_mean": float(np.mean([(item > 5).mean() for item in gray])),
        "black_frame_count": int(sum(float(item.mean()) < 0.2 for item in gray)),
    }


def audio_stream_count(path: Path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return len(json.loads(result.stdout).get("streams", []))


def expected_sample_contracts(selection: dict) -> dict[str, tuple]:
    if selection.get("schema") == "task420-dsec-full-selection/1":
        order_field = "sample_order"
    elif selection.get("schema") == "task420-dsec-pilot-selection/1":
        order_field = "pilot_order"
    else:
        raise ValueError("unsupported Task 420 selection schema")
    if selection["selected_count"] != len(selection["windows"]):
        raise ValueError("selection count does not match windows")
    contracts = {}
    for window in selection["windows"]:
        order = window.get(order_field)
        if not isinstance(order, int) or order < 0:
            raise ValueError(f"invalid {order_field}")
        sample_id = f"Task_420_rgb_to_event_camera_motion_translation_{order:09d}"
        contracts[sample_id] = (
            window["split"],
            window["sequence"],
            window["start_frame"],
            window["end_frame_exclusive"],
        )
    if len(contracts) != selection["selected_count"]:
        raise ValueError("selection sample orders are not unique")
    return contracts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--expected-sample-count", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"create-only refusal: audit output exists: {args.output}")
    if args.expected_sample_count is not None and args.expected_sample_count < 1:
        raise SystemExit("--expected-sample-count must be positive")

    selection = json.loads(args.selection.read_text()) if args.selection else None
    expected_contracts = expected_sample_contracts(selection) if selection else None
    expected_count = (
        len(expected_contracts)
        if expected_contracts is not None
        else args.expected_sample_count if args.expected_sample_count is not None else 8
    )
    if args.expected_sample_count is not None and args.expected_sample_count != expected_count:
        raise SystemExit("--expected-sample-count disagrees with --selection")

    sample_dirs = sorted(path for path in args.samples_root.iterdir() if path.is_dir() and not path.name.startswith("."))
    records = []
    source_intervals = set()
    failures = []
    if len(sample_dirs) != expected_count:
        failures.append(f"expected {expected_count} samples, got {len(sample_dirs)}")
    if expected_contracts is not None:
        observed_names = {path.name for path in sample_dirs}
        expected_names = set(expected_contracts)
        for name in sorted(expected_names - observed_names):
            failures.append(f"{name}: missing selected sample")
        for name in sorted(observed_names - expected_names):
            failures.append(f"{name}: not present in selection")
    video_hashes = set()
    for sample_dir in sample_dirs:
        try:
            metadata = validate_sample(sample_dir, expected_commit=args.expected_commit)
            if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
                failures.append(f"{sample_dir.name}: prompt mismatch")
            interval = (
                metadata["source"]["split"],
                metadata["optional"]["source_sequence"],
                metadata["optional"]["source_frame_start"],
                metadata["optional"]["source_frame_end_exclusive"],
            )
            if interval in source_intervals:
                failures.append(f"{sample_dir.name}: duplicate source interval")
            source_intervals.add(interval)
            if expected_contracts is not None and expected_contracts.get(sample_dir.name) != interval:
                failures.append(f"{sample_dir.name}: source interval does not match selection")
            input_path = sample_dir / "input_video.mp4"
            target_path = sample_dir / "target_video.mp4"
            input_hash = sha256_file(input_path)
            target_hash = sha256_file(target_path)
            if input_hash == target_hash:
                failures.append(f"{sample_dir.name}: byte-identical pair")
            if input_hash in video_hashes or target_hash in video_hashes:
                failures.append(f"{sample_dir.name}: duplicate video")
            video_hashes.update((input_hash, target_hash))
            input_metrics = decode_metrics(input_path)
            target_metrics = decode_metrics(target_path)
            if input_metrics["first_last_mean_absdiff"] < 0.03:
                failures.append(f"{sample_dir.name}: weak input motion")
            if target_metrics["active_pixel_fraction_mean"] < 0.002 or target_metrics["black_frame_count"]:
                failures.append(f"{sample_dir.name}: insufficient event activity")
            if target_metrics["mean_adjacent_absdiff"] < 0.001:
                failures.append(f"{sample_dir.name}: frozen event target")
            if audio_stream_count(input_path) or audio_stream_count(target_path):
                failures.append(f"{sample_dir.name}: audio present")
            event_stats = metadata["optional"]["event_statistics"]
            if event_stats["rectified_event_count"] <= 0 or event_stats["positive_event_count"] <= 0 or event_stats["negative_event_count"] <= 0:
                failures.append(f"{sample_dir.name}: invalid event counts")
            record = {
                "sample_id": sample_dir.name,
                "source_interval": interval,
                "input_sha256": input_hash,
                "target_sha256": target_hash,
                "input_metrics": input_metrics,
                "target_metrics": target_metrics,
                "event_statistics": event_stats,
                "pass": not any(message.startswith(sample_dir.name + ":") for message in failures),
            }
        except Exception as error:
            failures.append(f"{sample_dir.name}: audit exception: {type(error).__name__}: {error}")
            record = {
                "sample_id": sample_dir.name,
                "error": f"{type(error).__name__}: {error}",
                "pass": False,
            }
        records.append(record)
        print(
            f"audit {len(records):0{len(str(expected_count))}d}/{expected_count} "
            f"{sample_dir.name} pass={record['pass']}",
            flush=True,
        )
    payload = {
        "schema": "task420-dsec-audit/2",
        "expected_commit": args.expected_commit,
        "selection_sha256": sha256_file(args.selection) if args.selection else None,
        "expected_sample_count": expected_count,
        "sample_count": len(records),
        "failures": failures,
        "pass": not failures,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({"sample_count": len(records), "failure_count": len(failures), "pass": not failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
