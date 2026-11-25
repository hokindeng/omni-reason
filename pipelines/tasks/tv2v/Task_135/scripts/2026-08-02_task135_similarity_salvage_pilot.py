#!/usr/bin/env python3
"""Audit conservative similarity registration on remaining p95-only failures.

This is a dated, non-production pilot. It never changes inventories, policy, or media.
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
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from measure_spatial_quality import _decode_pair, _load_candidates  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_LOCAL_P95_MAX_PX,
    REGISTRATION_FEATURE_COUNT,
    REGISTRATION_FEATURE_RATIO_MAX,
    REGISTRATION_HOMOGRAPHY_REPROJECTION_MAX_PX,
    REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION,
    REGISTRATION_MAX_P95_DIAGONAL_FRACTION,
    REGISTRATION_MIN_CROPPED_VALID_FRACTION,
    REGISTRATION_MIN_FEATURE_MATCHES,
    REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION,
    REGISTRATION_MIN_HOMOGRAPHY_INLIERS,
)
from src.pipeline.measurement import measure_alignment  # noqa: E402
from src.pipeline.preprocessing import alignment_passes  # noqa: E402
from src.pipeline.registration import (  # noqa: E402
    RegistrationResult,
    _analysis_luma,
    _displacement_summary,
    _grid_displacements,
    _scale_homography_to_source,
    _warp_valid_mask_affine,
    common_output_crop,
)
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402

SCHEMA = "task-135-similarity-salvage-pilot/1"
MACHINE_REPORT_SCHEMA = "task-135-machine-quality-upper-bound/2"
SIMILARITY_SCALE_MIN = 0.98
SIMILARITY_SCALE_MAX = 1.02
SIMILARITY_ROTATION_MAX_DEGREES = 1.5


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


def _target_frames(
    machine_path: Path, metrics_path: Path
) -> tuple[list[str], list[tuple[str, int, float, float]]]:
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
    frames: list[tuple[str, int, float, float]] = []
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("candidate_key") not in key_set:
                continue
            p95 = row.get("local_p95_displacement_px")
            fraction = row.get("output_crop_fraction")
            if (
                not isinstance(p95, (int, float))
                or isinstance(p95, bool)
                or not isinstance(fraction, (int, float))
                or isinstance(fraction, bool)
            ):
                raise ValueError("target candidate has invalid spatial metric")
            if float(p95) > ALIGNMENT_LOCAL_P95_MAX_PX:
                frame_offset = row.get("frame_offset")
                if isinstance(frame_offset, bool) or not isinstance(frame_offset, int):
                    raise ValueError("target candidate has invalid frame offset")
                frames.append(
                    (
                        str(row["candidate_key"]),
                        frame_offset,
                        float(p95),
                        float(fraction),
                    )
                )
    frames.sort()
    if len(keys) != 33 or len(frames) != 406:
        raise ValueError(
            f"expected 33 candidates/406 frames, observed {len(keys)}/{len(frames)}"
        )
    return keys, frames


def _register_similarity(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> tuple[RegistrationResult, float, float]:
    if input_bgr.shape != target_bgr.shape:
        raise ValueError("input and target geometry differ")
    height, width = input_bgr.shape[:2]
    input_gray, input_scale = _analysis_luma(input_bgr)
    target_gray, target_scale = _analysis_luma(target_bgr)
    if input_scale != target_scale or input_gray.shape != target_gray.shape:
        raise AssertionError("equal source geometry produced unequal analysis geometry")
    detector = cv2.SIFT_create(
        nfeatures=REGISTRATION_FEATURE_COUNT,
        contrastThreshold=0.01,
        edgeThreshold=15,
    )
    input_points, input_descriptors = detector.detectAndCompute(input_gray, None)
    target_points, target_descriptors = detector.detectAndCompute(target_gray, None)
    if input_descriptors is None or target_descriptors is None:
        raise ValueError("similarity registration found no feature descriptors")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        target_descriptors, input_descriptors, k=2
    )
    accepted = [
        first
        for first, second in matches
        if first.distance < REGISTRATION_FEATURE_RATIO_MAX * second.distance
    ]
    if len(accepted) < REGISTRATION_MIN_FEATURE_MATCHES:
        raise ValueError(
            "similarity registration has insufficient feature matches: "
            f"{len(accepted)}"
        )
    target_xy = np.float32(
        [target_points[item.queryIdx].pt for item in accepted]
    ).reshape(-1, 1, 2)
    input_xy = np.float32(
        [input_points[item.trainIdx].pt for item in accepted]
    ).reshape(-1, 1, 2)
    cv2.setRNGSeed(135)
    analysis_affine, inlier_mask = cv2.estimateAffinePartial2D(
        target_xy,
        input_xy,
        method=cv2.RANSAC,
        ransacReprojThreshold=REGISTRATION_HOMOGRAPHY_REPROJECTION_MAX_PX,
        maxIters=10_000,
        confidence=0.999,
        refineIters=10,
    )
    if analysis_affine is None or inlier_mask is None:
        raise ValueError("similarity registration could not estimate a transform")
    inliers = int(np.count_nonzero(inlier_mask))
    if inliers < REGISTRATION_MIN_HOMOGRAPHY_INLIERS:
        raise ValueError(
            "similarity registration has insufficient inliers: " f"{inliers}"
        )
    analysis_homography = np.vstack(
        (analysis_affine.astype(np.float64), np.asarray((0.0, 0.0, 1.0)))
    )
    source_homography = _scale_homography_to_source(
        analysis_homography, input_scale
    )
    source_affine = source_homography[:2, :]
    linear = source_affine[:, :2]
    determinant = float(np.linalg.det(linear))
    if not np.all(np.isfinite(source_affine)) or determinant <= 0.0:
        raise ValueError("similarity registration produced an invalid matrix")
    scale = math.sqrt(determinant)
    rotation_degrees = math.degrees(math.atan2(linear[1, 0], linear[0, 0]))
    registered = cv2.warpAffine(
        target_bgr,
        source_affine,
        (width, height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_mask = _warp_valid_mask_affine(width, height, source_affine)
    median, p95, maximum = _displacement_summary(
        _grid_displacements(width, height, source_homography)
    )
    return (
        RegistrationResult(
            method="similarity",
            registered_target_bgr=np.ascontiguousarray(registered),
            valid_mask=np.ascontiguousarray(valid_mask),
            displacement_median_px=median,
            displacement_p95_px=p95,
            displacement_max_px=maximum,
            fold_fraction=0.0,
            feature_match_count=len(accepted),
            homography_inlier_count=inliers,
            homography_inlier_fraction=inliers / len(accepted),
            target_to_input_matrix=tuple(
                tuple(float(value) for value in row)
                for row in source_homography
            ),
        ),
        scale,
        rotation_degrees,
    )


def _safety_violations(
    result: RegistrationResult,
    *,
    width: int,
    height: int,
    output_crop_fraction: float,
    scale: float,
    rotation_degrees: float,
) -> list[str]:
    diagonal = math.hypot(width, height)
    violations: list[str] = []
    if result.fold_fraction != 0.0:
        violations.append("orientation_reversal")
    if (
        result.homography_inlier_fraction is None
        or result.homography_inlier_fraction
        < REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION
    ):
        violations.append("insufficient_inlier_fraction")
    if not SIMILARITY_SCALE_MIN <= scale <= SIMILARITY_SCALE_MAX:
        violations.append("scale_out_of_bounds")
    if abs(rotation_degrees) > SIMILARITY_ROTATION_MAX_DEGREES:
        violations.append("rotation_out_of_bounds")
    valid_fraction = float(
        np.mean(
            common_output_crop(result.valid_mask, output_crop_fraction) == 255
        )
    )
    if valid_fraction < REGISTRATION_MIN_CROPPED_VALID_FRACTION:
        violations.append("incomplete_cropped_support")
    if result.displacement_p95_px > diagonal * REGISTRATION_MAX_P95_DIAGONAL_FRACTION:
        violations.append("p95_displacement_too_large")
    if result.displacement_max_px > diagonal * REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION:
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
        for index, (
            stable_key,
            frame_offset,
            baseline_p95,
            crop_fraction,
        ) in enumerate(selected, start=1):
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
                similarity, scale, rotation = _register_similarity(
                    input_image, target_image
                )
                cropped_input = common_output_crop(input_image, crop_fraction)
                cropped_target = common_output_crop(
                    similarity.registered_target_bgr, crop_fraction
                )
                alignment = measure_alignment(cropped_input, cropped_target)
                violations = _safety_violations(
                    similarity,
                    width=input_image.shape[1],
                    height=input_image.shape[0],
                    output_crop_fraction=crop_fraction,
                    scale=scale,
                    rotation_degrees=rotation,
                )
                output_pass = alignment_passes(alignment)
                error = None
            except (ValueError, RuntimeError) as exception:
                similarity = None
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
                    "baseline_local_p95_px": baseline_p95,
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
                                common_output_crop(
                                    similarity.valid_mask, crop_fraction
                                )
                                == 255
                            )
                        )
                        if similarity
                        else None
                    ),
                    "similarity_feature_match_count": (
                        similarity.feature_match_count if similarity else None
                    ),
                    "similarity_inlier_count": (
                        similarity.homography_inlier_count if similarity else None
                    ),
                    "similarity_inlier_fraction": (
                        similarity.homography_inlier_fraction
                        if similarity
                        else None
                    ),
                    "similarity_displacement_median_px": (
                        similarity.displacement_median_px if similarity else None
                    ),
                    "similarity_displacement_p95_px": (
                        similarity.displacement_p95_px if similarity else None
                    ),
                    "similarity_displacement_max_px": (
                        similarity.displacement_max_px if similarity else None
                    ),
                }
            )
            if index % 25 == 0:
                print(f"pilot {index}/{len(selected)}", file=sys.stderr)

    safe_frames = {
        (str(row["candidate_key"]), int(row["frame_offset"]))
        for row in measurements
        if row["similarity_safe_and_passing"] is True
    }
    selected_by_candidate: dict[str, set[int]] = defaultdict(set)
    safe_by_candidate: dict[str, set[int]] = defaultdict(set)
    for stable_key, frame_offset, _, _ in selected:
        selected_by_candidate[stable_key].add(frame_offset)
    for stable_key, frame_offset in safe_frames:
        safe_by_candidate[stable_key].add(frame_offset)
    report = {
        "schema_version": SCHEMA,
        "production_policy_changed": False,
        "scope": "remaining local-p95-only candidates; currently failing frames only",
        "safety_limits": {
            "minimum_scale": SIMILARITY_SCALE_MIN,
            "maximum_scale": SIMILARITY_SCALE_MAX,
            "maximum_absolute_rotation_degrees": SIMILARITY_ROTATION_MAX_DEGREES,
            "minimum_cropped_valid_fraction": REGISTRATION_MIN_CROPPED_VALID_FRACTION,
            "minimum_inlier_fraction": REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION,
        },
        "implementation": {
            relative.as_posix(): _sha256(PIPELINE_ROOT / relative)
            for relative in (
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
                "fully_rescued_candidates_within_shard": report[
                    "fully_rescued_candidates_within_shard"
                ],
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
