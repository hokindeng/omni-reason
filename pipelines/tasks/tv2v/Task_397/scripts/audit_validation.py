#!/usr/bin/env python3
"""Deep-decode and audit Task 397 generated sample directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", required=True, type=Path)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--expected-count", required=True, type=int)
    return parser.parse_args()


def decoder(path: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def audit_pixels(sample: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    media = metadata["media"]["input"]
    width = int(media["width"])
    height = int(media["height"])
    frames = int(media["num_frames"])
    source_height = int(metadata["optional"]["source_height"])
    frame_bytes = width * height * 3
    source_bytes = width * source_height * 3
    panel_bytes = frame_bytes - source_bytes
    boundary_bytes = width * 4 * 3
    if panel_bytes <= 0:
        raise ValueError("trace panel is missing")
    input_process = decoder(sample / "input_video.mp4")
    target_process = decoder(sample / "target_video.mp4")
    assert input_process.stdout is not None and target_process.stdout is not None
    source_input_digest = hashlib.sha256()
    source_target_digest = hashlib.sha256()
    changed_panel_bytes = 0
    total_panel_bytes = 0
    input_panel_digests: set[str] = set()
    target_panel_digests: set[str] = set()
    for _ in range(frames):
        input_frame = read_exact(input_process.stdout, frame_bytes)
        target_frame = read_exact(target_process.stdout, frame_bytes)
        if len(input_frame) != frame_bytes or len(target_frame) != frame_bytes:
            raise ValueError("decoded frame count ended early")
        input_source = input_frame[:source_bytes]
        target_source = target_frame[:source_bytes]
        source_input_digest.update(input_source)
        source_target_digest.update(target_source)
        input_panel = input_frame[source_bytes + boundary_bytes :]
        target_panel = target_frame[source_bytes + boundary_bytes :]
        changed_panel_bytes += sum(a != b for a, b in zip(input_panel, target_panel))
        total_panel_bytes += panel_bytes - boundary_bytes
        input_panel_digests.add(hashlib.sha256(input_panel).hexdigest())
        target_panel_digests.add(hashlib.sha256(target_panel).hexdigest())
    if input_process.stdout.read(1) or target_process.stdout.read(1):
        raise ValueError("decoded frame count exceeds metadata")
    input_return = input_process.wait()
    target_return = target_process.wait()
    if input_return or target_return:
        raise ValueError("full video decode failed")
    if source_input_digest.digest() != source_target_digest.digest():
        raise ValueError("Input/Target decoded face-video regions differ")
    changed_fraction = changed_panel_bytes / total_panel_bytes
    if changed_fraction < 0.005:
        raise ValueError("annotated panel change is too small")
    if len(input_panel_digests) != 1:
        raise ValueError("Input trace panel is not temporally stable")
    if len(target_panel_digests) < max(2, frames // 10):
        raise ValueError("Target trace panel does not visibly advance")
    return {
        "frames_compared": frames,
        "decoded_source_region_equal": True,
        "changed_panel_byte_fraction": changed_fraction,
        "input_panel_unique_frames": len(input_panel_digests),
        "target_panel_unique_frames": len(target_panel_digests),
    }


def main() -> int:
    args = parse_args()
    if args.report.exists():
        raise ValueError("audit report collision")
    task_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(task_root))
    from core.base import file_sha256, validate_sample

    directories = sorted(path for path in args.samples_dir.iterdir() if path.is_dir())
    if len(directories) != args.expected_count:
        raise ValueError("sample directory count differs")
    records = []
    for index, directory in enumerate(directories, 1):
        metadata = validate_sample(directory, args.pipeline_commit, directory.name)
        pixel_audit = audit_pixels(directory, metadata)
        record = {
            "sample_id": directory.name,
            "input_sha256": file_sha256(directory / "input_video.mp4"),
            "target_sha256": file_sha256(directory / "target_video.mp4"),
            "prompt_sha256": file_sha256(directory / "prompt.txt"),
            "metadata_sha256": file_sha256(directory / "metadata.json"),
            **pixel_audit,
        }
        records.append(record)
        print(f"{index}/{len(directories)} {directory.name}", flush=True)
    payload = {
        "schema_version": "task397-validation-audit/1",
        "task_id": "Task_397",
        "task_name": "facepulse_trace",
        "pipeline_commit": args.pipeline_commit,
        "sample_count": len(records),
        "all_four_file_valid": True,
        "all_full_decode_valid": True,
        "all_decoded_source_regions_equal": True,
        "records": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_name(f".{args.report.name}.tmp")
    if temporary.exists():
        raise ValueError("temporary audit report collision")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.rename(temporary, args.report)
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "records"}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
