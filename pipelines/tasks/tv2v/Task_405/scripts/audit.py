#!/usr/bin/env python3
"""Independently audit a generated Task 405 sample directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    FPS,
    FRAME_COUNT,
    HEIGHT,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    SAMPLE_COUNT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
)


REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,profile,pix_fmt,width,height,"
            "avg_frame_rate,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(result.stdout)
    video_streams = [
        stream
        for stream in payload.get("streams", [])
        if stream.get("codec_type") == "video"
    ]
    if len(video_streams) != 1 or any(
        stream.get("codec_type") == "audio"
        for stream in payload.get("streams", [])
    ):
        raise ValueError(f"expected one video stream and no audio: {path}")
    stream = video_streams[0]
    fps = Fraction(stream["avg_frame_rate"])
    if (
        stream.get("codec_name") != "h264"
        or stream.get("profile") != "High"
        or stream.get("pix_fmt") != "yuv420p"
        or int(stream["width"]) != WIDTH
        or int(stream["height"]) != HEIGHT
        or fps != FPS
        or int(stream["nb_frames"]) != FRAME_COUNT
        or abs(float(payload["format"]["duration"]) - FRAME_COUNT / FPS) > 0.001
    ):
        raise ValueError(f"media contract mismatch: {path}")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return {
        "file": path.name,
        "width": WIDTH,
        "height": HEIGHT,
        "fps": float(FPS),
        "num_frames": FRAME_COUNT,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int, default=SAMPLE_COUNT)
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        parser.error("--expected-commit must be a full lowercase Git SHA")
    if args.expected_count <= 0:
        parser.error("--expected-count must be positive")
    return args


def main() -> None:
    args = parse_args()
    samples = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if len(samples) != args.expected_count:
        raise SystemExit(
            f"expected {args.expected_count} samples, observed {len(samples)}"
        )
    expected_sample_ids = [
        f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        for ordinal in range(1, args.expected_count + 1)
    ]
    if [sample.name for sample in samples] != expected_sample_ids:
        raise SystemExit("sample directory identities/order differ from deterministic prefix")
    rows = []
    for ordinal, sample in enumerate(samples, start=1):
        if {path.name for path in sample.iterdir()} != REQUIRED_FILES:
            raise SystemExit(f"four-file contract failed: {sample.name}")
        if any(not (sample / name).is_file() for name in REQUIRED_FILES):
            raise SystemExit(f"non-file payload found: {sample.name}")
        if (sample / "prompt.txt").read_bytes() != PROMPT.encode("utf-8"):
            raise SystemExit(f"prompt bytes differ: {sample.name}")
        metadata = json.loads(
            (sample / "metadata.json").read_text(encoding="utf-8")
        )
        validate_metadata(
            metadata,
            sample_id=sample.name,
            expected_commit=args.expected_commit,
            require_1_2=True,
        )
        if metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        }:
            raise SystemExit(f"task identity differs: {sample.name}")
        if metadata["pipeline"] != {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": args.expected_commit,
        }:
            raise SystemExit(f"pipeline provenance differs: {sample.name}")
        optional = metadata["optional"]
        expected_optional_keys = {
            "candidate_ordinal",
            "sequence_id",
            "source_frame_start",
            "source_frame_end",
            "window_position",
            "input_member_first",
            "input_member_last",
            "target_member_first",
            "target_member_last",
        }
        if set(optional) != expected_optional_keys:
            raise SystemExit(f"optional provenance fields differ: {sample.name}")
        sequence = optional["sequence_id"]
        first_frame = optional["source_frame_start"]
        last_frame = optional["source_frame_end"]
        if (
            optional["candidate_ordinal"] != ordinal
            or re.fullmatch(r"[0-9]{4}", sequence) is None
            or not isinstance(first_frame, int)
            or not isinstance(last_frame, int)
            or last_frame - first_frame + 1 != FRAME_COUNT
            or optional["window_position"]
            not in {"leading", "center", "trailing"}
        ):
            raise SystemExit(f"optional source interval is invalid: {sample.name}")
        expected_source_id = (
            f"sequence={sequence};camera=left;"
            f"frames={first_frame:04d}-{last_frame:04d}"
        )
        if metadata["source"]["sample_id"] != expected_source_id:
            raise SystemExit(f"source sample identity differs: {sample.name}")
        if metadata["source"] != {
            "dataset": "Spring v2.0 + RobustSpring v1.0",
            "split": "test",
            "sample_id": expected_source_id,
            "uri": RAW_PREFIX,
        }:
            raise SystemExit(f"source provenance differs: {sample.name}")
        expected_members = {
            "input_member_first": (
                f"rain/test/{sequence}/frame_left/frame_left_{first_frame:04d}.png"
            ),
            "input_member_last": (
                f"rain/test/{sequence}/frame_left/frame_left_{last_frame:04d}.png"
            ),
            "target_member_first": (
                f"spring/test/{sequence}/frame_left/frame_left_{first_frame:04d}.png"
            ),
            "target_member_last": (
                f"spring/test/{sequence}/frame_left/frame_left_{last_frame:04d}.png"
            ),
        }
        if any(optional[key] != value for key, value in expected_members.items()):
            raise SystemExit(f"source member provenance differs: {sample.name}")
        input_media = probe(sample / "input_video.mp4")
        target_media = probe(sample / "target_video.mp4")
        if metadata["media"] != {"input": input_media, "target": target_media}:
            raise SystemExit(f"metadata/media mismatch: {sample.name}")
        input_sha = sha256_file(sample / "input_video.mp4")
        target_sha = sha256_file(sample / "target_video.mp4")
        if input_sha == target_sha:
            raise SystemExit(f"input and target are byte-identical: {sample.name}")
        rows.append(
            {
                "sample_id": sample.name,
                "input_sha256": input_sha,
                "target_sha256": target_sha,
            }
        )
    print(
        json.dumps(
            {
                "schema": "task405-independent-audit/1",
                "status": "PASS",
                "sample_count": len(samples),
                "expected_commit": args.expected_commit,
                "samples": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
