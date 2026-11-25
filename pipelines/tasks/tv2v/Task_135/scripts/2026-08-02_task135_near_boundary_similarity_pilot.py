#!/usr/bin/env python3
"""Audit similarity registration on near-boundary machine exclusions."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import numpy as np  # noqa: E402

from measure_spatial_quality import _decode_pair, _load_candidates  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_GLOBAL_MAX_PX,
    ALIGNMENT_LOCAL_MEDIAN_MAX_PX,
    ALIGNMENT_LOCAL_P95_MAX_PX,
    ALIGNMENT_MIN_TEXTURED_CELLS,
    ALIGNMENT_REQUIRED_QUADRANTS,
)
from src.pipeline.measurement import measure_alignment  # noqa: E402
from src.pipeline.preprocessing import alignment_passes  # noqa: E402
from src.pipeline.registration import common_output_crop  # noqa: E402
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402

SCHEMA = "task-135-near-boundary-similarity-pilot/1"
MACHINE_SCHEMA = "task-135-machine-quality-upper-bound/2"
DEFAULT_MAX_FAILING_FRAMES = 10
EXPECTED_SCOPES = {10: (50, 194), 20: (69, 489)}
SPATIAL_REASONS = frozenset(
    {
        "alignment_global",
        "alignment_local_median",
        "alignment_local_p95",
        "insufficient_textured_cells",
        "insufficient_quadrant_coverage",
    }
)
ALLOWED_MACHINE_REASONS = SPATIAL_REASONS | {
    "temporal_alignment_indeterminate"
}


def _load_similarity_module() -> object:
    path = Path(__file__).with_name(
        "2026-08-02_task135_similarity_salvage_pilot.py"
    )
    spec = importlib.util.spec_from_file_location("task135_similarity_pilot", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load similarity pilot implementation")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SIMILARITY = _load_similarity_module()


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
    parser.add_argument(
        "--max-failing-frames",
        type=int,
        choices=tuple(EXPECTED_SCOPES),
        default=DEFAULT_MAX_FAILING_FRAMES,
    )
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


def _frame_spatial_reasons(row: dict[str, object]) -> list[str]:
    reasons: list[str] = []
    if row.get("global_displacement_px") is None or float(
        row["global_displacement_px"]
    ) > ALIGNMENT_GLOBAL_MAX_PX:
        reasons.append("alignment_global")
    if row.get("local_median_displacement_px") is None or float(
        row["local_median_displacement_px"]
    ) > ALIGNMENT_LOCAL_MEDIAN_MAX_PX:
        reasons.append("alignment_local_median")
    if row.get("local_p95_displacement_px") is None or float(
        row["local_p95_displacement_px"]
    ) > ALIGNMENT_LOCAL_P95_MAX_PX:
        reasons.append("alignment_local_p95")
    if int(row.get("textured_cell_count", -1)) < ALIGNMENT_MIN_TEXTURED_CELLS:
        reasons.append("insufficient_textured_cells")
    if int(row.get("textured_quadrant_count", -1)) < ALIGNMENT_REQUIRED_QUADRANTS:
        reasons.append("insufficient_quadrant_coverage")
    return reasons


def _target_frames(
    machine_path: Path, metrics_path: Path, max_failing_frames: int
) -> tuple[list[str], list[tuple[str, int, float, list[str]]]]:
    machine = _load(machine_path)
    if machine.get("schema_version") != MACHINE_SCHEMA:
        raise ValueError("unsupported machine report")
    machine_rows = machine.get("candidates")
    if not isinstance(machine_rows, list):
        raise ValueError("machine report has no candidates")
    eligible_scope = {
        str(row["stable_key"])
        for row in machine_rows
        if isinstance(row, dict)
        and row.get("machine_status") == "excluded"
        and set(row.get("machine_exclusion_reasons", [])) <= ALLOWED_MACHINE_REASONS
        and bool(set(row.get("machine_exclusion_reasons", [])) & SPATIAL_REASONS)
    }
    failing: dict[str, list[tuple[str, int, float, list[str]]]] = defaultdict(list)
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            stable_key = row.get("candidate_key")
            if stable_key not in eligible_scope:
                continue
            reasons = _frame_spatial_reasons(row)
            if reasons:
                failing[str(stable_key)].append(
                    (
                        str(stable_key),
                        int(row["frame_offset"]),
                        float(row["output_crop_fraction"]),
                        reasons,
                    )
                )
    keys = sorted(
        key for key, rows in failing.items() if len(rows) <= max_failing_frames
    )
    frames = sorted(row for key in keys for row in failing[key])
    expected_candidates, expected_frames = EXPECTED_SCOPES[max_failing_frames]
    if len(keys) != expected_candidates or len(frames) != expected_frames:
        raise ValueError(
            f"expected {expected_candidates} candidates/{expected_frames} frames, "
            f"observed {len(keys)}/{len(frames)}"
        )
    return keys, frames


def main() -> int:
    args = parse_args()
    candidates, _ = _load_candidates(args.inventory)
    candidate_by_key = {str(row["stable_key"]): row for row in candidates}
    target_keys, target_frames = _target_frames(
        args.machine_report, args.frame_metrics, args.max_failing_frames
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
        session = boto3.Session(profile_name=args.profile, region_name=args.region)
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
        for index, (stable_key, frame_offset, crop_fraction, baseline_reasons) in enumerate(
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
            try:
                result, scale, rotation = SIMILARITY._register_similarity(
                    input_image, target_image
                )
                alignment = measure_alignment(
                    common_output_crop(input_image, crop_fraction),
                    common_output_crop(result.registered_target_bgr, crop_fraction),
                )
                violations = SIMILARITY._safety_violations(
                    result,
                    width=input_image.shape[1],
                    height=input_image.shape[0],
                    output_crop_fraction=crop_fraction,
                    scale=scale,
                    rotation_degrees=rotation,
                )
                output_pass = alignment_passes(alignment)
                error = None
            except (ValueError, RuntimeError) as exception:
                result = None
                scale = None
                rotation = None
                alignment = None
                violations = ["registration_error"]
                output_pass = False
                error = str(exception)
            measurements.append(
                {
                    "candidate_key": stable_key,
                    "dataset": candidate["dataset"],
                    "frame_offset": frame_offset,
                    "output_crop_fraction": crop_fraction,
                    "baseline_spatial_reasons": baseline_reasons,
                    "similarity_output_passes_spatial_thresholds": output_pass,
                    "similarity_safety_violations": violations,
                    "similarity_safe_and_passing": output_pass and not violations,
                    "similarity_registration_error": error,
                    "similarity_scale": scale,
                    "similarity_rotation_degrees": rotation,
                    "similarity_alignment_global_px": (
                        alignment.global_displacement_px if alignment else None
                    ),
                    "similarity_alignment_local_median_px": (
                        alignment.local_median_displacement_px if alignment else None
                    ),
                    "similarity_alignment_local_p95_px": (
                        alignment.local_p95_displacement_px if alignment else None
                    ),
                    "similarity_cropped_valid_fraction": (
                        float(
                            np.mean(
                                common_output_crop(result.valid_mask, crop_fraction)
                                == 255
                            )
                        )
                        if result
                        else None
                    ),
                    "similarity_feature_match_count": (
                        result.feature_match_count if result else None
                    ),
                    "similarity_inlier_count": (
                        result.homography_inlier_count if result else None
                    ),
                    "similarity_inlier_fraction": (
                        result.homography_inlier_fraction if result else None
                    ),
                    "similarity_displacement_median_px": (
                        result.displacement_median_px if result else None
                    ),
                    "similarity_displacement_p95_px": (
                        result.displacement_p95_px if result else None
                    ),
                    "similarity_displacement_max_px": (
                        result.displacement_max_px if result else None
                    ),
                }
            )
            if index % 25 == 0:
                print(f"pilot {index}/{len(selected)}", file=sys.stderr)

    selected_by_candidate: dict[str, set[int]] = defaultdict(set)
    safe_by_candidate: dict[str, set[int]] = defaultdict(set)
    for stable_key, frame_offset, _, _ in selected:
        selected_by_candidate[stable_key].add(frame_offset)
    for row in measurements:
        if row["similarity_safe_and_passing"]:
            safe_by_candidate[str(row["candidate_key"])].add(
                int(row["frame_offset"])
            )
    report = {
        "schema_version": SCHEMA,
        "production_policy_changed": False,
        "scope": "near-boundary spatial exclusions with a bounded failing-frame count",
        "maximum_failing_frames_per_candidate": args.max_failing_frames,
        "implementation": {
            relative.as_posix(): _sha256(PIPELINE_ROOT / relative)
            for relative in (
                Path("scripts/2026-08-02_task135_near_boundary_similarity_pilot.py"),
                Path("scripts/2026-08-02_task135_similarity_salvage_pilot.py"),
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
        "safe_and_passing_frame_count": sum(
            row["similarity_safe_and_passing"] is True for row in measurements
        ),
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
                "safe_and_passing_frame_count": report[
                    "safe_and_passing_frame_count"
                ],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
