#!/usr/bin/env python3
"""Audit all 10,030 source videos and freeze the complete Gate A census."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (
    SEGMENTATION_BYTES,
    SEGMENTATION_RELEASE,
    SEGMENTATION_URL,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_EXPECTED_UNITS,
    SOURCE_URL,
)
from src.pipeline.source import (
    canonical_json_sha256,
    load_candidates,
    probe_video,
    sha256_file,
)


def _probe(arguments: tuple[str, str]) -> tuple[str, dict]:
    name, raw_path = arguments
    probe = probe_video(Path(raw_path))
    return name, {
        "bytes": probe.bytes,
        "sha256": probe.sha256,
        "decoded_shape": [
            probe.num_frames,
            probe.height,
            probe.width,
            3,
        ],
        "container_fps": probe.fps,
        "channel_sum_rgb": list(probe.channel_sum),
        "channel_square_sum_rgb": list(probe.channel_square_sum),
        "pixel_count": probe.pixel_count,
    }


def _write_new_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("short write while sealing source census")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    args = parser.parse_args()

    archive = args.archive.resolve()
    source_root = args.source_root.resolve()
    weights = args.weights.resolve()
    if archive.stat().st_size != SOURCE_ARCHIVE_BYTES:
        parser.error("source archive byte size differs from the published object")
    archive_sha = sha256_file(archive)
    if archive_sha != SOURCE_ARCHIVE_SHA256:
        parser.error("source archive SHA-256 differs from the published LFS oid")
    if weights.stat().st_size != SEGMENTATION_BYTES:
        parser.error("segmentation checkpoint byte size differs from v1.0.0")
    candidates = load_candidates(source_root)
    jobs = [
        (candidate.file_name, str(candidate.source_path(source_root)))
        for candidate in candidates
    ]
    videos: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, (name, record) in enumerate(executor.map(_probe, jobs), 1):
            videos[name] = record
            if index % 250 == 0 or index == len(jobs):
                print(json.dumps({"audited": index, "total": len(jobs)}), flush=True)

    totals = [0, 0, 0]
    square_totals = [0, 0, 0]
    pixel_count = 0
    container_fps = Counter()
    for record in videos.values():
        for channel in range(3):
            totals[channel] += record["channel_sum_rgb"][channel]
            square_totals[channel] += record["channel_square_sum_rgb"][channel]
        pixel_count += record["pixel_count"]
        container_fps[f"{record['container_fps']:.6f}"] += 1
    mean = [value / pixel_count for value in totals]
    variance = [
        max(0.0, square_totals[channel] / pixel_count - mean[channel] ** 2)
        for channel in range(3)
    ]
    std = [math.sqrt(value) for value in variance]
    split_counts = Counter(candidate.split for candidate in candidates)
    ef_histogram = Counter(str(int(candidate.ef)) for candidate in candidates)
    report = {
        "schema_version": "task616-source-census/1",
        "status": "PASS",
        "source": {
            "url": SOURCE_URL,
            "archive_bytes": SOURCE_ARCHIVE_BYTES,
            "archive_sha256": archive_sha,
            "filelist_sha256": sha256_file(source_root / "FileList.csv"),
        },
        "segmentation_model": {
            "release": SEGMENTATION_RELEASE,
            "url": SEGMENTATION_URL,
            "bytes": SEGMENTATION_BYTES,
            "sha256": sha256_file(weights),
        },
        "source_row_count": len(candidates),
        "decoded_count": len(videos),
        "qualified_count": len(videos),
        "rejected_count": 0,
        "expected_full_units": SOURCE_EXPECTED_UNITS,
        "split_counts": dict(sorted(split_counts.items())),
        "ef_histogram": dict(sorted(ef_histogram.items(), key=lambda item: int(item[0]))),
        "container_fps_counts": dict(sorted(container_fps.items())),
        "known_upstream_fps_discrepancy": (
            "FileList.csv declares 32 FPS while the published AVI writer default is 30 FPS; "
            "the decoded container rate is authoritative for synchronized outputs."
        ),
        "known_upstream_geometry_discrepancy": (
            "Every published FileList.csv row contains FrameHeight=192, FrameWidth=112, "
            "and NumberOfFrames=8 while the AVI decodes as 192 frames at 112x112; the "
            "exact published tuple is mapped to decoded geometry and every AVI is then "
            "independently checked."
        ),
        "normalization": {
            "population": "all decoded RGB pixels from all 10,030 videos",
            "mean_rgb": mean,
            "std_rgb": std,
            "pixel_count_per_channel": pixel_count,
        },
        "ordering": "ascending normalized FileName; zero-based canonical output ordinal",
        "videos": dict(sorted(videos.items())),
    }
    if len(videos) != SOURCE_EXPECTED_UNITS:
        parser.error("complete decoded census did not contain 10,030 videos")
    report["census_sha256"] = canonical_json_sha256(report)
    _write_new_json(args.output.resolve(), report)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
