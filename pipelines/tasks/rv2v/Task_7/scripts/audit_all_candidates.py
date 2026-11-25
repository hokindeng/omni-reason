#!/usr/bin/env python3
"""Fully decode and identity-audit every Task 7 Reference-bearing candidate."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import av
import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.census import (  # noqa: E402
    analyze_members,
    canonical_json_bytes,
    digest,
    distribution,
    validate_candidate_prompt,
)
from src.config import RAW_BUCKET, REVISION, TASK_ID, TASK_NAME  # noqa: E402

SCHEMA_VERSION = "task7-refvideo6m-complete-media-audit/1"


def file_sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def stream_member(archive: zipfile.ZipFile, member: str, destination: Path) -> str:
    value = hashlib.sha256()
    with archive.open(member) as source, destination.open("xb") as target:
        while True:
            chunk = source.read(4 * 1024 * 1024)
            if not chunk:
                break
            value.update(chunk)
            target.write(chunk)
    return value.hexdigest()


def compact_gray(frame: av.VideoFrame, width: int = 16, height: int = 16) -> bytes:
    converted = frame.reformat(width=width, height=height, format="gray")
    plane = converted.planes[0]
    raw = bytes(plane)
    stride = plane.line_size
    return b"".join(raw[row * stride : row * stride + width] for row in range(height))


def average_hash(gray: bytes) -> str:
    if not gray:
        raise ValueError("empty perceptual frame")
    mean = sum(gray) / len(gray)
    bits = 0
    packed = bytearray()
    for index, value in enumerate(gray, 1):
        bits = (bits << 1) | int(value >= mean)
        if index % 8 == 0:
            packed.append(bits)
            bits = 0
    if len(gray) % 8:
        packed.append(bits << (8 - len(gray) % 8))
    return packed.hex()


def rational_text(value: Any) -> str | None:
    if value is None:
        return None
    fraction = Fraction(value)
    return f"{fraction.numerator}/{fraction.denominator}"


def decode_video(path: Path) -> dict[str, Any]:
    gray_frames: list[bytes] = []
    pts_values: list[int] = []
    with av.open(str(path), mode="r") as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError(f"expected one video stream, observed {len(streams)}")
        stream = streams[0]
        codec = stream.codec_context.name
        width = stream.codec_context.width
        height = stream.codec_context.height
        average_rate = stream.average_rate
        time_base = stream.time_base
        for frame in container.decode(stream):
            if frame.width != width or frame.height != height:
                raise ValueError("mid-stream geometry change")
            gray_frames.append(compact_gray(frame))
            if frame.pts is not None:
                pts_values.append(int(frame.pts))
        container_duration = container.duration
    if not gray_frames:
        raise ValueError("video decoded zero frames")
    if pts_values and len(pts_values) != len(gray_frames):
        raise ValueError("partial PTS coverage")
    if pts_values and any(right <= left for left, right in zip(pts_values, pts_values[1:])):
        raise ValueError("video PTS are not strictly increasing")
    positions = (0, len(gray_frames) // 2, len(gray_frames) - 1)
    signatures = [average_hash(gray_frames[index]) for index in positions]
    if average_rate:
        duration_seconds = float(Fraction(len(gray_frames), 1) / Fraction(average_rate))
    elif pts_values and time_base:
        duration_seconds = float((pts_values[-1] - pts_values[0] + 1) * time_base)
    elif container_duration:
        duration_seconds = float(container_duration / av.time_base)
    else:
        duration_seconds = None
    return {
        "codec": codec,
        "width": int(width),
        "height": int(height),
        "average_rate": rational_text(average_rate),
        "frame_count": len(gray_frames),
        "duration_seconds": duration_seconds,
        "pts_complete": len(pts_values) == len(gray_frames),
        "pts_first": pts_values[0] if pts_values else None,
        "pts_last": pts_values[-1] if pts_values else None,
        "time_base": rational_text(time_base),
        "perceptual_ahash_3frame": signatures,
    }


def decode_reference(path: Path) -> dict[str, Any]:
    with av.open(str(path), mode="r") as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError(f"expected one Reference image stream, observed {len(streams)}")
        stream = streams[0]
        frames = list(container.decode(stream))
        codec = stream.codec_context.name
    if len(frames) != 1:
        raise ValueError(f"expected one Reference frame, observed {len(frames)}")
    frame = frames[0]
    return {
        "codec": codec,
        "width": frame.width,
        "height": frame.height,
        "perceptual_ahash": average_hash(compact_gray(frame)),
    }


def pair_alignment(input_media: dict[str, Any], target_media: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "geometry_equal": (
            input_media["width"], input_media["height"]
        ) == (target_media["width"], target_media["height"]),
        "average_rate_equal": input_media["average_rate"] == target_media["average_rate"],
        "frame_count_equal": input_media["frame_count"] == target_media["frame_count"],
        "pts_coverage_equal": input_media["pts_complete"] == target_media["pts_complete"],
    }
    left_duration = input_media["duration_seconds"]
    right_duration = target_media["duration_seconds"]
    checks["duration_equal"] = (
        left_duration is not None
        and right_duration is not None
        and abs(float(left_duration) - float(right_duration)) <= 1e-6
    )
    return {"checks": checks, "pass": all(checks.values())}


def download_archive(client: Any, archive: dict[str, Any], destination: Path) -> str:
    request = {
        "Bucket": RAW_BUCKET,
        "Key": archive["key"],
        "VersionId": archive["version_id"],
    }
    for attempt in range(6):
        temporary = destination.with_suffix(".partial")
        try:
            value = hashlib.sha256()
            observed = 0
            response = client.get_object(**request)
            with temporary.open("wb") as handle:
                while True:
                    chunk = response["Body"].read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    observed += len(chunk)
                    value.update(chunk)
                    handle.write(chunk)
            if observed != int(archive["bytes"]):
                raise IOError(
                    f"archive byte mismatch: expected {archive['bytes']}, observed {observed}"
                )
            temporary.replace(destination)
            return value.hexdigest()
        except Exception:
            temporary.unlink(missing_ok=True)
            if attempt == 5:
                raise
            time.sleep(1.0 * (2**attempt))
    raise AssertionError("unreachable")


def audit_candidate(
    archive: zipfile.ZipFile,
    candidate: dict[str, Any],
    temporary_root: Path,
) -> dict[str, Any]:
    source_id = candidate["source_sample_id"]
    prompt_payload = archive.read(candidate["members"]["prompt"]["path"])
    prompt = validate_candidate_prompt(candidate, prompt_payload)
    with tempfile.TemporaryDirectory(prefix=f"{source_id}-", dir=temporary_root) as name:
        root = Path(name)
        paths = {
            "input": root / "input_video.mp4",
            "target": root / "target_video.mp4",
            "reference": root / "reference_image1.jpeg",
        }
        sha256 = {
            kind: stream_member(archive, candidate["members"][kind]["path"], path)
            for kind, path in paths.items()
        }
        input_media = decode_video(paths["input"])
        target_media = decode_video(paths["target"])
        reference_media = decode_reference(paths["reference"])
    alignment = pair_alignment(input_media, target_media)
    if not alignment["pass"]:
        raise ValueError(f"Input/Target alignment failed: {alignment['checks']}")
    return {
        "source_sample_id": source_id,
        "shard": candidate["shard"],
        "members": candidate["members"],
        "prompt": prompt,
        "sha256": sha256,
        "input": input_media,
        "target": target_media,
        "reference": reference_media,
        "alignment": alignment,
    }


def read_checkpoint(path: Path, archive: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        result = json.load(handle)
    if result.get("archive") != archive or result.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"stale checkpoint: {path}")
    return result


def write_checkpoint(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    temporary.replace(path)


def process_archive(
    archive_identity: dict[str, Any], output_dir: str, scratch_dir: str
) -> dict[str, Any]:
    output_root = Path(output_dir)
    scratch_root = Path(scratch_dir)
    checkpoint = output_root / "shards" / f"{int(archive_identity['shard']):03d}.json.gz"
    cached = read_checkpoint(checkpoint, archive_identity)
    if cached is not None:
        return {
            "shard": archive_identity["shard"],
            "accepted": len(cached["accepted"]),
            "excluded": len(cached["excluded"]),
            "cached": True,
        }

    client = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(
            max_pool_connections=4,
            read_timeout=300,
            retries={"max_attempts": 8, "mode": "adaptive"},
        ),
    )
    process_root = scratch_root / f"worker-{os.getpid()}"
    process_root.mkdir(parents=True, exist_ok=True)
    archive_path = process_root / f"{int(archive_identity['shard']):03d}.zip"
    archive_sha256 = download_archive(client, archive_identity, archive_path)
    accepted: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        with zipfile.ZipFile(archive_path) as handle:
            member_census = analyze_members(handle.infolist(), archive_identity)
            for candidate in member_census.pop("candidates"):
                try:
                    accepted.append(audit_candidate(handle, candidate, process_root))
                except Exception as exc:
                    excluded.append(
                        {
                            "source_sample_id": candidate["source_sample_id"],
                            "reason": type(exc).__name__,
                            "detail": str(exc),
                            "traceback": traceback.format_exc(limit=8),
                        }
                    )
    finally:
        archive_path.unlink(missing_ok=True)
    result = {
        "schema_version": SCHEMA_VERSION,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source_revision": REVISION,
        "archive": archive_identity,
        "archive_sha256": archive_sha256,
        "member_census": member_census,
        "accepted": accepted,
        "excluded": excluded,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_checkpoint(checkpoint, result)
    return {
        "shard": archive_identity["shard"],
        "accepted": len(accepted),
        "excluded": len(excluded),
        "cached": False,
    }


def load_shard_results(output_dir: Path, archives: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for archive in archives:
        path = output_dir / "shards" / f"{int(archive['shard']):03d}.json.gz"
        result = read_checkpoint(path, archive)
        if result is None:
            raise ValueError(f"missing completed checkpoint: {path}")
        rows.append(result)
    return rows


def media_distribution(rows: list[dict[str, Any]], kind: str, field: str) -> dict[str, Any]:
    values = [row[kind][field] for row in rows]
    counts = Counter(str(value) for value in values)
    numeric = [value for value in values if isinstance(value, (int, float)) and value is not None]
    return {
        "counts": dict(sorted(counts.items())),
        "distribution": distribution(numeric) if numeric else None,
    }


def consolidate(
    output_dir: Path,
    archives: list[dict[str, Any]],
    source_inventory_sha256: str,
) -> dict[str, Any]:
    shard_results = load_shard_results(output_dir, archives)
    accepted = [row for shard in shard_results for row in shard["accepted"]]
    excluded = [
        {"shard": shard["archive"]["shard"], **row}
        for shard in shard_results
        for row in shard["excluded"]
    ]
    accepted.sort(key=lambda row: (int(row["shard"]), row["source_sample_id"]))
    exact_input_groups: dict[str, list[str]] = defaultdict(list)
    perceptual_input_groups: dict[str, list[str]] = defaultdict(list)
    for row in accepted:
        exact_input_groups[row["sha256"]["input"]].append(row["source_sample_id"])
        perceptual_key = "|".join(row["input"]["perceptual_ahash_3frame"])
        perceptual_input_groups[perceptual_key].append(row["source_sample_id"])
    exact_duplicates = {
        key: members for key, members in exact_input_groups.items() if len(members) > 1
    }
    perceptual_duplicates = {
        key: members for key, members in perceptual_input_groups.items() if len(members) > 1
    }
    identity = [
        {
            "source_sample_id": row["source_sample_id"],
            "shard": row["shard"],
            "sha256": row["sha256"],
            "members": row["members"],
        }
        for row in accepted
    ]
    report = {
        "schema_version": SCHEMA_VERSION,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source_revision": REVISION,
        "source_inventory_sha256": source_inventory_sha256,
        "archive_count": len(archives),
        "structural_candidates": sum(
            int(shard["member_census"]["eligible_count"]) for shard in shard_results
        ),
        "accepted_count": len(accepted),
        "excluded_count": len(excluded),
        "accepted_identity_sha256": digest(identity),
        "exclusions": excluded,
        "media": {
            kind: {
                field: media_distribution(accepted, kind, field)
                for field in (
                    ("width", "height", "frame_count", "duration_seconds", "average_rate")
                    if kind != "reference"
                    else ("width", "height")
                )
            }
            for kind in ("input", "target", "reference")
        },
        "alignment_pass_count": sum(row["alignment"]["pass"] for row in accepted),
        "prompt_instruction_count": media_distribution(
            [{"prompt": {"instruction_count": len(row["prompt"]["instructions"])}} for row in accepted],
            "prompt",
            "instruction_count",
        ),
        "duplicates": {
            "exact_input_group_count": len(exact_duplicates),
            "exact_input_sample_count": sum(len(value) for value in exact_duplicates.values()),
            "three_frame_ahash_group_count": len(perceptual_duplicates),
            "three_frame_ahash_sample_count": sum(
                len(value) for value in perceptual_duplicates.values()
            ),
            "exact_input_groups": exact_duplicates,
            "three_frame_ahash_groups": perceptual_duplicates,
        },
        "candidate_records": accepted,
    }
    output = output_dir / "complete-audit.json.gz"
    write_checkpoint(output, report)
    summary = {key: value for key, value in report.items() if key != "candidate_records"}
    summary_path = output_dir / "complete-audit-summary.json"
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_bytes(canonical_json_bytes(summary))
    temporary.replace(summary_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-census", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--first-shard", type=int)
    parser.add_argument("--last-shard", type=int)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 32:
        raise SystemExit("--workers must be in [1, 32]")
    source = json.loads(args.source_census.read_text(encoding="utf-8"))
    archives = source["source"]["objects"]
    if args.first_shard is not None:
        archives = [row for row in archives if int(row["shard"]) >= args.first_shard]
    if args.last_shard is not None:
        archives = [row for row in archives if int(row["shard"]) <= args.last_shard]
    if not archives:
        raise SystemExit("selected zero archives")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    failures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(
                process_archive, archive, str(args.output_dir), str(args.scratch_dir)
            ): archive
            for archive in archives
        }
        for future in concurrent.futures.as_completed(pending):
            archive = pending[future]
            try:
                result = future.result()
                print(
                    f"shard={result['shard']} accepted={result['accepted']} "
                    f"excluded={result['excluded']} cached={result['cached']} "
                    f"elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failures.append(
                    {
                        "shard": archive["shard"],
                        "reason": type(exc).__name__,
                        "detail": str(exc),
                    }
                )
                print(f"FAILED shard={archive['shard']} error={exc}", flush=True)
    if failures:
        failure_path = args.output_dir / "run-failures.json"
        failure_path.write_bytes(canonical_json_bytes(failures))
        raise SystemExit(f"{len(failures)} shard workers failed; rerun resumes completed shards")
    summary = consolidate(
        args.output_dir,
        archives,
        source["source"]["inventory_sha256"],
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "duplicates"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
