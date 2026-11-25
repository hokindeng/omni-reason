#!/usr/bin/env python3
"""Audit direct dense flow on frames from local-p95-only excluded candidates.

This is a dated, non-production pilot. It never changes candidate inventories or media.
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
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import numpy as np  # noqa: E402

from measure_spatial_quality import (  # noqa: E402
    _decode_pair,
    _load_candidates,
)
from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_LOCAL_P95_MAX_PX,
    REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION,
    REGISTRATION_MAX_P95_DIAGONAL_FRACTION,
    REGISTRATION_MIN_CROPPED_VALID_FRACTION,
)
from src.pipeline.measurement import measure_alignment  # noqa: E402
from src.pipeline.preprocessing import alignment_passes  # noqa: E402
from src.pipeline.registration import (  # noqa: E402
    common_output_crop,
    register_dense_flow,
)
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402

SCHEMA = "task-135-dense-flow-salvage-pilot/1"
MACHINE_REPORT_SCHEMA = "task-135-machine-quality-upper-bound/2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", action="append", required=True, type=Path)
    parser.add_argument("--machine-report", required=True, type=Path)
    parser.add_argument("--frame-metrics", required=True, type=Path)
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


def _load_object(path: Path) -> dict[str, object]:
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
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _target_frames(
    machine_path: Path, metrics_path: Path
) -> tuple[list[str], list[tuple[str, int, float]]]:
    machine = _load_object(machine_path)
    if machine.get("schema_version") != MACHINE_REPORT_SCHEMA:
        raise ValueError("unsupported machine report")
    candidates = machine.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("machine report has no candidates")
    keys = sorted(
        str(row["stable_key"])
        for row in candidates
        if isinstance(row, dict)
        and row.get("machine_exclusion_reasons") == ["alignment_local_p95"]
    )
    key_set = set(keys)
    frames: list[tuple[str, int, float]] = []
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("candidate_key") not in key_set:
                continue
            p95 = row.get("local_p95_displacement_px")
            if not isinstance(p95, (int, float)) or isinstance(p95, bool):
                raise ValueError("target candidate has nonnumeric local p95")
            if float(p95) > ALIGNMENT_LOCAL_P95_MAX_PX:
                frame_offset = row.get("frame_offset")
                if isinstance(frame_offset, bool) or not isinstance(frame_offset, int):
                    raise ValueError("target candidate has invalid frame offset")
                frames.append((str(row["candidate_key"]), frame_offset, float(p95)))
    frames.sort()
    if len(keys) != 45 or len(frames) != 423:
        raise ValueError(
            f"expected 45 candidates/423 frames, observed {len(keys)}/{len(frames)}"
        )
    return keys, frames


def _dense_safety_violations(result: object, width: int, height: int) -> list[str]:
    diagonal = math.hypot(width, height)
    violations: list[str] = []
    if result.fold_fraction != 0.0:
        violations.append("mapping_fold")
    valid_fraction = float(np.mean(common_output_crop(result.valid_mask) == 255))
    if valid_fraction < REGISTRATION_MIN_CROPPED_VALID_FRACTION:
        violations.append("incomplete_cropped_support")
    if (
        result.displacement_p95_px
        > diagonal * REGISTRATION_MAX_P95_DIAGONAL_FRACTION
    ):
        violations.append("p95_displacement_too_large")
    if (
        result.displacement_max_px
        > diagonal * REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION
    ):
        violations.append("maximum_displacement_too_large")
    return violations


def main() -> int:
    args = parse_args()
    all_candidates, _ = _load_candidates(args.inventory)
    candidate_by_key = {str(row["stable_key"]): row for row in all_candidates}
    target_keys, target_frames = _target_frames(
        args.machine_report, args.frame_metrics
    )
    selected = [
        row
        for index, row in enumerate(target_frames)
        if index % args.shard_count == args.shard_index
    ]
    measurements: list[dict[str, object]] = []
    with contextlib.ExitStack() as stack:
        import boto3

        bucket, key = parse_s3_uri(args.did_s3_uri)
        session = boto3.Session(
            profile_name=args.profile, region_name=args.region
        )
        reader = S3RangeReader(
            session.client("s3"),
            bucket=bucket,
            key=key,
            version_id=args.did_version_id,
            expected_size=args.did_expected_size,
        )
        stack.callback(reader.close)
        did_archive = stack.enter_context(zipfile.ZipFile(reader))
        did_name_counts = Counter(info.filename for info in did_archive.infolist())
        for index, (stable_key, frame_offset, baseline_p95) in enumerate(
            selected, start=1
        ):
            candidate = candidate_by_key[stable_key]
            input_image, target_image, _, _, errors = _decode_pair(
                candidate,
                frame_offset,
                sdsd_root=args.sdsd_root,
                did_archive=did_archive,
                did_name_counts=did_name_counts,
            )
            if errors or input_image is None or target_image is None:
                raise ValueError(f"{stable_key}/{frame_offset}: source decode failed")
            if input_image.shape != target_image.shape:
                raise ValueError(f"{stable_key}/{frame_offset}: geometry mismatch")
            try:
                dense = register_dense_flow(input_image, target_image)
                cropped_input = common_output_crop(input_image)
                cropped_target = common_output_crop(dense.registered_target_bgr)
                alignment = measure_alignment(cropped_input, cropped_target)
                violations = _dense_safety_violations(
                    dense, input_image.shape[1], input_image.shape[0]
                )
                output_pass = alignment_passes(alignment)
                error = None
            except (ValueError, RuntimeError) as exception:
                dense = None
                alignment = None
                violations = ["registration_error"]
                output_pass = False
                error = str(exception)
            measurements.append(
                {
                    "candidate_key": stable_key,
                    "dataset": candidate["dataset"],
                    "frame_offset": frame_offset,
                    "baseline_local_p95_px": baseline_p95,
                    "dense_output_passes_spatial_thresholds": output_pass,
                    "dense_safety_violations": violations,
                    "dense_safe_and_passing": output_pass and not violations,
                    "dense_registration_error": error,
                    "dense_alignment_global_px": (
                        alignment.global_displacement_px if alignment else None
                    ),
                    "dense_alignment_local_median_px": (
                        alignment.local_median_displacement_px if alignment else None
                    ),
                    "dense_alignment_local_p95_px": (
                        alignment.local_p95_displacement_px if alignment else None
                    ),
                    "dense_fold_fraction": dense.fold_fraction if dense else None,
                    "dense_cropped_valid_fraction": (
                        float(
                            np.mean(common_output_crop(dense.valid_mask) == 255)
                        )
                        if dense
                        else None
                    ),
                    "dense_displacement_median_px": (
                        dense.displacement_median_px if dense else None
                    ),
                    "dense_displacement_p95_px": (
                        dense.displacement_p95_px if dense else None
                    ),
                    "dense_displacement_max_px": (
                        dense.displacement_max_px if dense else None
                    ),
                }
            )
            if index % 25 == 0:
                print(f"pilot {index}/{len(selected)}", file=sys.stderr)

    safe_frames = {
        (str(row["candidate_key"]), int(row["frame_offset"]))
        for row in measurements
        if row["dense_safe_and_passing"] is True
    }
    selected_by_candidate: dict[str, set[int]] = defaultdict(set)
    safe_by_candidate: dict[str, set[int]] = defaultdict(set)
    for stable_key, frame_offset, _ in selected:
        selected_by_candidate[stable_key].add(frame_offset)
    for stable_key, frame_offset in safe_frames:
        safe_by_candidate[stable_key].add(frame_offset)
    report = {
        "schema_version": SCHEMA,
        "production_policy_changed": False,
        "scope": "local-p95-only excluded candidates; currently failing frames only",
        "implementation": {
            relative.as_posix(): _sha256(PIPELINE_ROOT / relative)
            for relative in (
                Path("scripts/2026-08-02_task135_dense_flow_salvage_pilot.py"),
                Path("src/pipeline/config.py"),
                Path("src/pipeline/measurement.py"),
                Path("src/pipeline/registration.py"),
            )
        },
        "inputs": {
            "machine_report": {
                "file": args.machine_report.name,
                "sha256": _sha256(args.machine_report),
            },
            "frame_metrics": {
                "file": args.frame_metrics.name,
                "sha256": _sha256(args.frame_metrics),
            },
            "did": {
                "uri": args.did_s3_uri,
                "version_id": args.did_version_id,
                "expected_size": args.did_expected_size,
            },
        },
        "target_candidate_count": len(target_keys),
        "target_frame_count": len(target_frames),
        "shard_count": args.shard_count,
        "shard_index": args.shard_index,
        "measured_frame_count": len(measurements),
        "safe_and_passing_frame_count": len(safe_frames),
        "fully_rescued_candidates_within_shard": sorted(
            key
            for key, offsets in selected_by_candidate.items()
            if offsets == safe_by_candidate[key]
        ),
        "measurements": measurements,
    }
    _safe_write(args.output, report)
    print(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "shard_index": args.shard_index,
                "measured_frame_count": len(measurements),
                "safe_and_passing_frame_count": len(safe_frames),
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
