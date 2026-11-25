#!/usr/bin/env python3
"""Measure Task 135 temporal offset, cut mismatch, and mixed-scene facts."""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(SCRIPT_ROOT))

import cv2  # noqa: E402

from measure_spatial_quality import (  # noqa: E402
    _decode_pair,
    _load_candidates,
    _safe_write,
    _sha256,
)
from src.pipeline.config import (  # noqa: E402
    TEMPORAL_ANALYSIS_MAX_DIMENSION,
    TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN,
    TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES,
    TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN,
    TEMPORAL_DESCRIPTOR_MAX_DIMENSION,
    TEMPORAL_MIN_INFORMATIVE_TRANSITIONS,
    TEMPORAL_MIN_TRANSITION_ENERGY,
    TEMPORAL_OFFSET_RADIUS,
    TEMPORAL_OFFSET_SCORE_MARGIN_MIN,
    WINDOW_FRAMES,
)
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402
from src.pipeline.temporal import (  # noqa: E402
    TEMPORAL_MEASUREMENTS_SCHEMA,
    measure_temporal_alignment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure temporal alignment and cut facts over Task 135 candidates"
    )
    parser.add_argument("--inventory", action="append", required=True, type=Path)
    parser.add_argument("--sdsd-root", type=Path)
    did_source = parser.add_mutually_exclusive_group()
    did_source.add_argument("--did-zip", type=Path)
    did_source.add_argument("--did-s3-uri")
    parser.add_argument("--did-version-id")
    parser.add_argument("--did-expected-size", type=int)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--dataset", choices=("SDSD", "DID"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--first-n", type=int)
    parser.add_argument("--shard-count", type=int)
    parser.add_argument("--shard-index", type=int)
    args = parser.parse_args()
    if args.first_n is not None and args.first_n < 1:
        parser.error("--first-n must be positive")
    if (args.shard_count is None) != (args.shard_index is None):
        parser.error("--shard-count and --shard-index must be used together")
    if args.shard_count is not None:
        if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
            parser.error("invalid shard configuration")
        if args.first_n is not None:
            parser.error("--first-n cannot be combined with sharding")
    requested = {args.dataset} if args.dataset else {"SDSD", "DID"}
    if "SDSD" in requested and args.sdsd_root is None:
        parser.error("--sdsd-root is required when measuring SDSD")
    if "DID" in requested and args.did_zip is None and args.did_s3_uri is None:
        parser.error("--did-zip or --did-s3-uri is required when measuring DID")
    if args.did_s3_uri is not None:
        if args.did_version_id is None or args.did_expected_size is None:
            parser.error(
                "--did-version-id and --did-expected-size are required with --did-s3-uri"
            )
        if args.did_expected_size < 1:
            parser.error("--did-expected-size must be positive")
    elif args.did_version_id is not None or args.did_expected_size is not None:
        parser.error("--did-version-id/--did-expected-size require --did-s3-uri")
    return args


def _implementation_identity() -> list[dict[str, str]]:
    relative_paths = (
        Path("scripts/measure_temporal_quality.py"),
        Path("scripts/measure_spatial_quality.py"),
        Path("src/pipeline/config.py"),
        Path("src/pipeline/measurement.py"),
        Path("src/pipeline/s3_range.py"),
        Path("src/pipeline/temporal.py"),
    )
    return [
        {"file": path.as_posix(), "sha256": _sha256(PIPELINE_ROOT / path)}
        for path in relative_paths
    ]


def _empty_measurement(
    candidate: dict[str, object], errors: list[str]
) -> dict[str, object]:
    return {
        "candidate_key": candidate["stable_key"],
        "dataset": candidate["dataset"],
        "decoded_frame_pair_count": WINDOW_FRAMES
        - sum(error.startswith("frame_") for error in errors),
        "offset_scores": [],
        "best_offset_frames": None,
        "zero_offset_score": None,
        "runner_up_score": None,
        "best_score_margin": None,
        "temporal_alignment_indeterminate": True,
        "temporal_indeterminate_reason": "decode_or_geometry_failure",
        "input_transition_energy_median": None,
        "target_transition_energy_median": None,
        "input_cut_offsets": [],
        "target_cut_offsets": [],
        "hard_cut_mismatch_offsets": [],
        "mixed_scene_offsets": [],
        "error_codes": sorted(set(errors)),
    }


def _measure_candidate(
    candidate: dict[str, object],
    *,
    sdsd_root: Path | None,
    did_archive: zipfile.ZipFile | None,
    did_name_counts: Counter[str],
) -> dict[str, object]:
    input_frames = []
    target_frames = []
    errors: list[str] = []
    for frame_offset in range(WINDOW_FRAMES):
        input_frame, target_frame, _, _, frame_errors = _decode_pair(
            candidate,
            frame_offset,
            sdsd_root=sdsd_root,
            did_archive=did_archive,
            did_name_counts=did_name_counts,
        )
        if frame_errors or input_frame is None or target_frame is None:
            errors.append(f"frame_{frame_offset:02d}_decode_failure")
            continue
        if input_frame.shape != target_frame.shape:
            errors.append(f"frame_{frame_offset:02d}_geometry_mismatch")
            continue
        input_frames.append(input_frame)
        target_frames.append(target_frame)
    if errors or len(input_frames) != WINDOW_FRAMES:
        return _empty_measurement(candidate, errors)
    measurement = measure_temporal_alignment(input_frames, target_frames)
    return {
        "candidate_key": candidate["stable_key"],
        "dataset": candidate["dataset"],
        "decoded_frame_pair_count": WINDOW_FRAMES,
        "offset_scores": [
            {
                "offset_frames": item.offset_frames,
                "score": item.score,
                "informative_transition_count": item.informative_transition_count,
            }
            for item in measurement.offset_scores
        ],
        "best_offset_frames": measurement.best_offset_frames,
        "zero_offset_score": measurement.zero_offset_score,
        "runner_up_score": measurement.runner_up_score,
        "best_score_margin": measurement.best_score_margin,
        "temporal_alignment_indeterminate": (
            measurement.temporal_alignment_indeterminate
        ),
        "temporal_indeterminate_reason": (measurement.temporal_indeterminate_reason),
        "input_transition_energy_median": (measurement.input_transition_energy_median),
        "target_transition_energy_median": (
            measurement.target_transition_energy_median
        ),
        "input_cut_offsets": list(measurement.input_cut_offsets),
        "target_cut_offsets": list(measurement.target_cut_offsets),
        "hard_cut_mismatch_offsets": list(measurement.hard_cut_mismatch_offsets),
        "mixed_scene_offsets": list(measurement.mixed_scene_offsets),
        "error_codes": [],
    }


def main() -> int:
    args = parse_args()
    candidates, inventory_identities = _load_candidates(args.inventory)
    inventory_candidate_count = len(candidates)
    requested_datasets = {args.dataset} if args.dataset else {"SDSD", "DID"}
    dataset_candidates = [
        row for row in candidates if row["dataset"] in requested_datasets
    ]
    selected = dataset_candidates
    if args.shard_count is not None:
        selected = [
            row
            for index, row in enumerate(dataset_candidates)
            if index % args.shard_count == args.shard_index
        ]
    elif args.first_n is not None:
        selected = dataset_candidates[: args.first_n]
    if args.sdsd_root is not None and not args.sdsd_root.is_dir():
        raise ValueError("--sdsd-root must be an existing directory")
    if args.did_zip is not None and not args.did_zip.is_file():
        raise ValueError("--did-zip must be an existing file")

    measurements: list[dict[str, object]] = []
    did_input: dict[str, object] | None = None
    with contextlib.ExitStack() as stack:
        did_archive: zipfile.ZipFile | None = None
        if "DID" in requested_datasets:
            if args.did_zip is not None:
                did_archive = stack.enter_context(zipfile.ZipFile(args.did_zip))
                did_input = {
                    "kind": "local",
                    "archive_name": args.did_zip.name,
                    "archive_size_bytes": args.did_zip.stat().st_size,
                }
            else:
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
                did_input = {
                    "kind": "s3_range",
                    "uri": reader.identity.uri,
                    "archive_name": PurePosixPath(key).name,
                    "archive_size_bytes": reader.identity.size_bytes,
                    "version_id": reader.identity.version_id,
                }
        did_name_counts: Counter[str] = (
            Counter(info.filename for info in did_archive.infolist())
            if did_archive is not None
            else Counter()
        )
        for index, candidate in enumerate(selected, start=1):
            measurements.append(
                _measure_candidate(
                    candidate,
                    sdsd_root=args.sdsd_root,
                    did_archive=did_archive,
                    did_name_counts=did_name_counts,
                )
            )
            if index % 10 == 0:
                print(
                    f"measured {index}/{len(selected)} temporal candidates",
                    file=sys.stderr,
                )

    indeterminate_count = sum(
        bool(row["temporal_alignment_indeterminate"]) for row in measurements
    )
    nonzero_count = sum(
        row["best_offset_frames"] not in (None, 0)
        and not bool(row["temporal_alignment_indeterminate"])
        for row in measurements
    )
    cut_mismatch_count = sum(
        bool(row["hard_cut_mismatch_offsets"]) for row in measurements
    )
    mixed_scene_count = sum(bool(row["mixed_scene_offsets"]) for row in measurements)
    error_count = sum(bool(row["error_codes"]) for row in measurements)
    report: dict[str, object] = {
        "schema_version": TEMPORAL_MEASUREMENTS_SCHEMA,
        "coverage_complete_for_selected_candidates": len(measurements) == len(selected),
        "covers_full_inventory": len(selected) == inventory_candidate_count,
        "covers_selected_datasets": len(selected) == len(dataset_candidates),
        "selected_datasets": sorted(requested_datasets),
        "selection": {
            "first_n": args.first_n,
            "shard_count": args.shard_count,
            "shard_index": args.shard_index,
        },
        "method": {
            "offset_radius_frames": TEMPORAL_OFFSET_RADIUS,
            "analysis_maximum_dimension": TEMPORAL_ANALYSIS_MAX_DIMENSION,
            "descriptor_maximum_dimension": TEMPORAL_DESCRIPTOR_MAX_DIMENSION,
            "minimum_transition_energy": TEMPORAL_MIN_TRANSITION_ENERGY,
            "minimum_informative_transitions": (TEMPORAL_MIN_INFORMATIVE_TRANSITIONS),
            "offset_score_margin_min": TEMPORAL_OFFSET_SCORE_MARGIN_MIN,
            "cut_pixel_difference_min": TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN,
            "cut_histogram_distance_min": (TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN),
            "cut_match_tolerance_frames": (TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES),
        },
        "runtime": {
            "python": (
                f"{sys.version_info.major}.{sys.version_info.minor}."
                f"{sys.version_info.micro}"
            ),
            "numpy": importlib.metadata.version("numpy"),
            "opencv_python_headless": importlib.metadata.version(
                "opencv-python-headless"
            ),
            "opencv_runtime": cv2.__version__,
        },
        "implementation": _implementation_identity(),
        "inputs": {
            "inventories": inventory_identities,
            "sdsd_directory_name": (
                args.sdsd_root.name if args.sdsd_root is not None else None
            ),
            "did_archive": did_input,
        },
        "inventory_candidate_count": inventory_candidate_count,
        "selected_dataset_candidate_count": len(dataset_candidates),
        "measured_candidate_count": len(measurements),
        "temporal_indeterminate_candidate_count": indeterminate_count,
        "temporal_nonzero_offset_candidate_count": nonzero_count,
        "hard_cut_mismatch_candidate_count": cut_mismatch_count,
        "mixed_scene_candidate_count": mixed_scene_count,
        "error_candidate_count": error_count,
        "measurements": measurements,
    }
    _safe_write(args.output, report)
    print(
        json.dumps(
            {
                "schema_version": TEMPORAL_MEASUREMENTS_SCHEMA,
                "measured_candidate_count": len(measurements),
                "temporal_indeterminate_candidate_count": indeterminate_count,
                "temporal_nonzero_offset_candidate_count": nonzero_count,
                "hard_cut_mismatch_candidate_count": cut_mismatch_count,
                "mixed_scene_candidate_count": mixed_scene_count,
                "error_candidate_count": error_count,
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
