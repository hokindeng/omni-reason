#!/usr/bin/env python3
"""Read-only machine audit for Task 328 Gate B, Full pilot, or Full shards."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from PIL import Image


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample_directory  # noqa: E402
from scripts.generate import safe_source_path, sha256_file, validate_selection, verify_source  # noqa: E402
from src.pipeline.config import FPS, NUM_FRAMES, TASK_SLUG  # noqa: E402
from src.pipeline.panel import render_panel  # noqa: E402


PSNR_PATTERN = re.compile(r"average:([0-9.]+|inf)")


def command(arguments: list[str], *, text: bool = False, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        arguments,
        check=True,
        capture_output=True,
        text=text,
        timeout=timeout,
    )


def probe(path: Path, expected_width: int) -> dict[str, Any]:
    payload = json.loads(
        command(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,profile,width,height,pix_fmt,avg_frame_rate,nb_read_frames:format=duration",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            timeout=120,
        ).stdout
    )
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    if (
        stream.get("codec_name") != "h264"
        or stream.get("profile") != "High"
        or stream.get("pix_fmt") != "yuv420p"
        or int(stream.get("width", 0)) != expected_width
        or int(stream.get("height", 0)) != 512
        or Fraction(stream.get("avg_frame_rate", "0/1")) != Fraction(FPS, 1)
        or int(stream.get("nb_read_frames", 0)) != NUM_FRAMES
    ):
        raise ValueError(f"browser media contract differs: {path}: {stream}")
    return {
        "codec": stream["codec_name"],
        "profile": stream["profile"],
        "pixel_format": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": FPS,
        "num_frames": int(stream["nb_read_frames"]),
        "duration_seconds": float(payload["format"]["duration"]),
    }


def left_region_psnr(input_path: Path, target_path: Path) -> float:
    result = command(
        [
            "ffmpeg",
            "-v",
            "info",
            "-i",
            str(input_path),
            "-i",
            str(target_path),
            "-lavfi",
            "[0:v]crop=512:512:0:0[a];[1:v]crop=512:512:0:0[b];[a][b]psnr",
            "-f",
            "null",
            "-",
        ],
        text=True,
        timeout=180,
    )
    match = PSNR_PATTERN.search(result.stderr)
    if not match:
        raise ValueError("FFmpeg did not report left-region PSNR")
    return math.inf if match.group(1) == "inf" else float(match.group(1))


def decoded_panel(path: Path, frame_index: int) -> Image.Image:
    payload = command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{frame_index}),crop=512:512:512:0",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        timeout=120,
    ).stdout
    if len(payload) != 512 * 512 * 3:
        raise ValueError("decoded Panel frame has unexpected byte count")
    return Image.frombytes("RGB", (512, 512), payload)


def mean_absolute_error(left: Image.Image, right: Image.Image) -> float:
    if left.size != right.size:
        raise ValueError("image geometry differs")
    a = left.tobytes()
    b = right.tobytes()
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def atomic_write_new_or_equal(path: Path, value: bytes) -> None:
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError("existing audit output differs")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def audit_one(
    item: tuple[dict[str, Any], str],
    *,
    validation_root: Path,
    expected_commit: str,
    prompt_bytes: bytes,
) -> dict[str, Any]:
    sample, sample_id = item
    root = validation_root / sample_id
    validate_sample_directory(root, expected_commit=expected_commit)
    if (root / "prompt.txt").read_bytes() != prompt_bytes:
        raise ValueError(f"prompt bytes differ: {sample_id}")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    if metadata["optional"]["answer_spans"] != sample["answer_spans"]:
        raise ValueError(f"answer spans differ: {sample_id}")
    if metadata["optional"]["objects"] != sample["objects"]:
        raise ValueError(f"object names differ: {sample_id}")
    media_paths = {
        "input": root / "input_video.mp4",
        "target": root / "target_video.mp4",
        "reference": root / "reference" / "auxiliary.mp4",
    }
    media = {
        "input": probe(media_paths["input"], 1024),
        "target": probe(media_paths["target"], 1024),
        "reference": probe(media_paths["reference"], 512),
    }
    psnr = left_region_psnr(media_paths["input"], media_paths["target"])
    if psnr < 50:
        raise ValueError(f"Input/Target ego regions differ: {sample_id}: {psnr}")
    # The PSNR pass strictly decodes every Input and Target frame.  Reference
    # is not part of that filter graph, so retain one independent strict full
    # decode for it.  ``probe`` already counts all frames for all three media.
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(media_paths["reference"]),
            "-f",
            "null",
            "-",
        ],
        timeout=180,
    )
    blank_error = mean_absolute_error(decoded_panel(media_paths["input"], 0), render_panel(sample["objects"]))
    if blank_error > 3.0:
        raise ValueError(f"Input blank Panel differs: {sample_id}: {blank_error}")
    panel_checks = []
    for span in sample["answer_spans"]:
        frame_index = span["start"]
        error = mean_absolute_error(
            decoded_panel(media_paths["target"], frame_index),
            render_panel(sample["objects"], span["answers"]),
        )
        if error > 3.0:
            raise ValueError(f"Target Panel differs: {sample_id} frame {frame_index}: {error}")
        panel_checks.append({"frame_index": frame_index, "mean_absolute_error": error})
    objects = {}
    for relative in (
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
        "reference/auxiliary.mp4",
    ):
        path = root / relative
        objects[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return {
        "sample_id": sample_id,
        "candidate_ordinal": sample["candidate_ordinal"],
        "media": media,
        "input_target_ego_psnr_db": "inf" if math.isinf(psnr) else psnr,
        "input_blank_panel_mean_absolute_error": blank_error,
        "target_panel_checks": panel_checks,
        "objects": objects,
        "pass": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=TASK_ROOT / "verification" / "gate_b_selection.json")
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--sample-stop", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    selection_bytes = args.selection.read_bytes()
    selection = json.loads(selection_bytes)
    samples = validate_selection(selection)
    sample_stop = len(samples) if args.sample_stop is None else args.sample_stop
    if not 0 <= args.sample_start < sample_stop <= len(samples):
        raise ValueError("audit sample range is outside the validated selection")
    selected_samples = samples[args.sample_start:sample_stop]
    expected_ids = [
        f"{TASK_SLUG}_{index:09d}" for index in range(args.sample_start, sample_stop)
    ]
    observed_ids = sorted(path.name for path in args.validation_root.iterdir() if path.is_dir())
    if observed_ids != expected_ids:
        raise ValueError("Validation sample roster differs")
    prompt_bytes = (TASK_ROOT / "prompt.txt").read_bytes()
    unique_sources: dict[str, dict[str, Any]] = {}
    for sample in selected_samples:
        for identity in sample["source_assets"].values():
            unique_sources[identity["path"]] = identity
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                lambda item: verify_source(
                    safe_source_path(args.source_root, item["path"]), item
                ),
                unique_sources.values(),
            )
        )
        records = list(
            pool.map(
                lambda item: audit_one(
                    item,
                    validation_root=args.validation_root,
                    expected_commit=args.expected_commit,
                    prompt_bytes=prompt_bytes,
                ),
                zip(selected_samples, expected_ids),
            )
        )
    report: dict[str, Any] = {
        "schema": {
            "task328-gate-b-selection/1": "task328-gate-b-validation-audit/1",
            "task328-full-pilot-selection/1": "task328-full-pilot-audit/1",
            "task328-full-selection/1": "task328-full-shard-audit/1",
        }[selection["schema"]],
        "pipeline_commit": args.expected_commit,
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "formal_validation_unit_count": len(records),
        "sample_range": [args.sample_start, sample_stop],
        "payload_object_count": len(records) * 5,
        "payload_bytes": sum(item["bytes"] for row in records for item in row["objects"].values()),
        "checks": {
            "metadata_1_0": "PASS",
            "five_part_layout": "PASS",
            "source_byte_identity": "PASS",
            "browser_media": "PASS",
            "input_blank_panel": "PASS",
            "target_answer_panels": "PASS",
            "input_target_ego_timeline": "PASS",
        },
        "pass": True,
        "samples": records,
    }
    encoded = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if args.output:
        atomic_write_new_or_equal(args.output, encoded)
    print(json.dumps({"status": "PASS", "samples": len(records), "payload_bytes": report["payload_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
