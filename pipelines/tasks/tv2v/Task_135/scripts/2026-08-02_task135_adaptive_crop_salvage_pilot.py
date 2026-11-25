#!/usr/bin/env python3
"""Audit smaller shared crops for local-p95-only excluded Task 135 candidates.

This dated pilot measures but never changes inventories, policy, or source media.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from measure_spatial_quality import _decode_pair, _load_candidates  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_GLOBAL_MAX_PX,
    ALIGNMENT_LOCAL_MEDIAN_MAX_PX,
    ALIGNMENT_LOCAL_P95_MAX_PX,
    ALIGNMENT_MIN_TEXTURED_CELLS,
    ALIGNMENT_REQUIRED_QUADRANTS,
    WINDOW_FRAMES,
)
from src.pipeline.measurement import measure_alignment  # noqa: E402
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402

SCHEMA = "task-135-adaptive-crop-salvage-pilot/1"
MACHINE_REPORT_SCHEMA = "task-135-machine-quality-upper-bound/2"
CROP_FRACTIONS = (0.85, 0.80, 0.75, 0.70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", action="append", required=True, type=Path)
    parser.add_argument("--machine-report", required=True, type=Path)
    parser.add_argument("--sdsd-root", required=True, type=Path)
    parser.add_argument("--did-s3-uri", required=True)
    parser.add_argument("--did-version-id", required=True)
    parser.add_argument("--did-expected-size", required=True, type=int)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--shard-count", required=True, type=int)
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("invalid shard selection")
    return args


def _load(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top level must be an object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"refusing to overwrite different pilot: {path}")
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _crop(frame: object, fraction: float) -> object:
    height, width = frame.shape[:2]
    crop_height = int(math.floor(height * fraction))
    crop_width = int(math.floor(width * fraction))
    crop_height -= crop_height % 2
    crop_width -= crop_width % 2
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return frame[top : top + crop_height, left : left + crop_width].copy()


def _alignment_reasons(measurement: object) -> list[str]:
    reasons: list[str] = []
    if measurement.global_displacement_px > ALIGNMENT_GLOBAL_MAX_PX:
        reasons.append("alignment_global")
    if (
        measurement.local_median_displacement_px is None
        or measurement.local_median_displacement_px
        > ALIGNMENT_LOCAL_MEDIAN_MAX_PX
    ):
        reasons.append("alignment_local_median")
    if (
        measurement.local_p95_displacement_px is None
        or measurement.local_p95_displacement_px > ALIGNMENT_LOCAL_P95_MAX_PX
    ):
        reasons.append("alignment_local_p95")
    if measurement.textured_cell_count < ALIGNMENT_MIN_TEXTURED_CELLS:
        reasons.append("insufficient_textured_cells")
    if measurement.textured_quadrant_count < ALIGNMENT_REQUIRED_QUADRANTS:
        reasons.append("insufficient_quadrant_coverage")
    return reasons


def main() -> int:
    args = parse_args()
    machine = _load(args.machine_report)
    if machine.get("schema_version") != MACHINE_REPORT_SCHEMA:
        raise ValueError("unsupported machine report")
    machine_rows = machine.get("candidates")
    if not isinstance(machine_rows, list):
        raise ValueError("machine report has no candidates")
    target_keys = sorted(
        str(row["stable_key"])
        for row in machine_rows
        if isinstance(row, dict)
        and row.get("machine_exclusion_reasons") == ["alignment_local_p95"]
    )
    if len(target_keys) != 45:
        raise ValueError(f"expected 45 target candidates, observed {len(target_keys)}")
    selected_keys = [
        key
        for index, key in enumerate(target_keys)
        if index % args.shard_count == args.shard_index
    ]
    candidates, _ = _load_candidates(args.inventory)
    candidate_by_key = {str(row["stable_key"]): row for row in candidates}

    rows: list[dict[str, object]] = []
    with contextlib.ExitStack() as stack:
        import boto3

        bucket, object_key = parse_s3_uri(args.did_s3_uri)
        session = boto3.Session(
            profile_name=args.profile, region_name=args.region
        )
        reader = S3RangeReader(
            session.client("s3"),
            bucket=bucket,
            key=object_key,
            version_id=args.did_version_id,
            expected_size=args.did_expected_size,
        )
        stack.callback(reader.close)
        did_archive = stack.enter_context(zipfile.ZipFile(reader))
        did_name_counts = Counter(info.filename for info in did_archive.infolist())

        for candidate_index, stable_key in enumerate(selected_keys, start=1):
            candidate = candidate_by_key[stable_key]
            per_fraction: dict[str, dict[str, object]] = {
                f"{fraction:.2f}": {
                    "failed_frame_offsets": [],
                    "reason_counts": Counter(),
                    "maximum_global_px": 0.0,
                    "maximum_local_median_px": 0.0,
                    "maximum_local_p95_px": 0.0,
                    "minimum_textured_cells": 2**31 - 1,
                    "minimum_textured_quadrants": 2**31 - 1,
                }
                for fraction in CROP_FRACTIONS
            }
            for frame_offset in range(WINDOW_FRAMES):
                input_image, target_image, _, _, errors = _decode_pair(
                    candidate,
                    frame_offset,
                    sdsd_root=args.sdsd_root,
                    did_archive=did_archive,
                    did_name_counts=did_name_counts,
                )
                if errors or input_image is None or target_image is None:
                    raise ValueError(f"{stable_key}/{frame_offset}: decode failed")
                if input_image.shape != target_image.shape:
                    raise ValueError(f"{stable_key}/{frame_offset}: geometry mismatch")
                for fraction in CROP_FRACTIONS:
                    measurement = measure_alignment(
                        _crop(input_image, fraction),
                        _crop(target_image, fraction),
                    )
                    reasons = _alignment_reasons(measurement)
                    summary = per_fraction[f"{fraction:.2f}"]
                    if reasons:
                        summary["failed_frame_offsets"].append(frame_offset)
                        summary["reason_counts"].update(reasons)
                    summary["maximum_global_px"] = max(
                        summary["maximum_global_px"],
                        measurement.global_displacement_px,
                    )
                    if measurement.local_median_displacement_px is not None:
                        summary["maximum_local_median_px"] = max(
                            summary["maximum_local_median_px"],
                            measurement.local_median_displacement_px,
                        )
                    if measurement.local_p95_displacement_px is not None:
                        summary["maximum_local_p95_px"] = max(
                            summary["maximum_local_p95_px"],
                            measurement.local_p95_displacement_px,
                        )
                    summary["minimum_textured_cells"] = min(
                        summary["minimum_textured_cells"],
                        measurement.textured_cell_count,
                    )
                    summary["minimum_textured_quadrants"] = min(
                        summary["minimum_textured_quadrants"],
                        measurement.textured_quadrant_count,
                    )
            for summary in per_fraction.values():
                summary["failed_frame_count"] = len(
                    summary["failed_frame_offsets"]
                )
                summary["passes_all_60_frames"] = not summary[
                    "failed_frame_offsets"
                ]
                summary["reason_counts"] = dict(summary["reason_counts"])
            selected_fraction = next(
                (
                    f"{fraction:.2f}"
                    for fraction in CROP_FRACTIONS
                    if per_fraction[f"{fraction:.2f}"]["passes_all_60_frames"]
                ),
                None,
            )
            rows.append(
                {
                    "stable_key": stable_key,
                    "dataset": candidate["dataset"],
                    "largest_passing_crop_fraction": selected_fraction,
                    "crop_results": per_fraction,
                }
            )
            print(
                f"pilot {candidate_index}/{len(selected_keys)} {stable_key}",
                file=sys.stderr,
            )

    report = {
        "schema_version": SCHEMA,
        "production_policy_changed": False,
        "scope": "all frames of local-p95-only excluded candidates",
        "crop_fractions": list(CROP_FRACTIONS),
        "implementation": {
            relative.as_posix(): _sha256(PIPELINE_ROOT / relative)
            for relative in (
                Path("scripts/2026-08-02_task135_adaptive_crop_salvage_pilot.py"),
                Path("src/pipeline/config.py"),
                Path("src/pipeline/measurement.py"),
            )
        },
        "inputs": {
            "machine_report": {
                "file": args.machine_report.name,
                "sha256": _sha256(args.machine_report),
            },
            "did": {
                "uri": args.did_s3_uri,
                "version_id": args.did_version_id,
                "expected_size": args.did_expected_size,
            },
        },
        "target_candidate_count": len(target_keys),
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "measured_candidate_count": len(rows),
        "rescued_candidate_count": sum(
            row["largest_passing_crop_fraction"] is not None for row in rows
        ),
        "candidates": rows,
    }
    _safe_write(args.output, report)
    print(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "shard_index": args.shard_index,
                "measured_candidate_count": len(rows),
                "rescued_candidate_count": report["rescued_candidate_count"],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
