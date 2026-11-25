#!/usr/bin/env python3
"""Audit locally acquired Task 405 open-movie source objects."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rate(value: str) -> Fraction:
    numerator, denominator = value.split("/", 1)
    return Fraction(int(numerator), int(denominator))


def expected_filename(item: dict[str, Any]) -> str:
    return (
        f'{item["source_id"]}__{item["release_id"]}__'
        f'f{item["format_id"]}.{item["container"]}'
    )


def audit_one(raw_root: Path, item: dict[str, Any]) -> dict[str, Any]:
    filename = expected_filename(item)
    path = raw_root / filename
    observed_bytes = path.stat().st_size
    if observed_bytes != item["expected_bytes"]:
        raise ValueError(
            f"source byte length differs for {filename}: "
            f"expected {item['expected_bytes']}, observed {observed_bytes}"
        )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(probe.stdout)
    videos = [stream for stream in payload["streams"] if stream["codec_type"] == "video"]
    audios = [stream for stream in payload["streams"] if stream["codec_type"] == "audio"]
    if len(videos) != 1 or audios:
        raise ValueError(f"expected one video stream and no audio: {filename}")
    video = videos[0]
    duration = Fraction(payload["format"]["duration"])
    if (
        video["codec_name"] != "h264"
        or video["pix_fmt"] != "yuv420p"
        or video["width"] != item["width"]
        or video["height"] != item["height"]
        or rate(video["avg_frame_rate"]) != item["fps"]
        or int(payload["format"]["size"]) != observed_bytes
        # Page metadata is integer-second rounded; the media timeline is the
        # authoritative value and must remain within one second of that record.
        or abs(float(duration) - item["duration_seconds"]) > 1.0
    ):
        raise ValueError(f"source media contract differs: {filename}")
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
    candidate_count = int(duration * 24 // 81)
    return {
        "source_id": item["source_id"],
        "release_id": item["release_id"],
        "filename": filename,
        "bytes": observed_bytes,
        "sha256": sha256_file(path),
        "codec": video["codec_name"],
        "pix_fmt": video["pix_fmt"],
        "width": video["width"],
        "height": video["height"],
        "fps": str(rate(video["avg_frame_rate"])),
        "duration_seconds": str(duration),
        "decoded_frame_count": int(video["nb_read_frames"]),
        "raw_nonoverlapping_81_frame_candidates": candidate_count,
        "full_decode": "pass",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("schema") != "task405-open-movie-acquisition-plan/1":
        raise SystemExit("acquisition plan schema is invalid")
    objects = plan.get("objects")
    if not isinstance(objects, list) or len(objects) != 11:
        raise SystemExit("acquisition plan must contain exactly 11 objects")
    expected = {expected_filename(item) for item in objects}
    observed = {path.name for path in args.raw_root.iterdir() if path.is_file()}
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise SystemExit(f"Raw inventory differs; missing={missing}; extra={extra}")
    with ThreadPoolExecutor(max_workers=3) as executor:
        audited = list(executor.map(lambda item: audit_one(args.raw_root, item), objects))
    result = {
        "schema": "task405-open-movie-acquisition-audit/1",
        "plan_sha256": sha256_file(args.plan),
        "object_count": len(audited),
        "total_bytes": sum(item["bytes"] for item in audited),
        "total_raw_nonoverlapping_81_frame_candidates": sum(
            item["raw_nonoverlapping_81_frame_candidates"] for item in audited
        ),
        "objects": audited,
    }
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    try:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(rendered)
    except FileExistsError as error:
        raise SystemExit(f"refusing to overwrite audit: {args.output}") from error
    print(rendered, end="")


if __name__ == "__main__":
    main()
