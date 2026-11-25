#!/usr/bin/env python3
"""Measure Task 135 decode, geometry, spatial alignment, and SDSD clipping.

This intentionally emits an intermediate schema. Temporal alignment, hard-cut, mixed-scene,
DID lens-contamination, and privacy findings remain required before the final quality builder can
produce an eligible-candidate manifest.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Callable

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.pipeline.config import (  # noqa: E402
    ALIGNMENT_ANALYSIS_CENTRAL_FRACTION,
    ALIGNMENT_ANALYSIS_MAX_DIMENSION,
    ALIGNMENT_LOCAL_GRID_COLUMNS,
    ALIGNMENT_LOCAL_GRID_ROWS,
    ALIGNMENT_PHASE_RESPONSE_MIN,
    ALIGNMENT_TEXTURE_GRADIENT_RMS_MIN,
    REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS,
    REGISTRATION_OUTPUT_CENTRAL_FRACTION,
    SDSD_CLIPPED_RGB_THRESHOLD,
    WINDOW_FRAMES,
)
from src.pipeline.measurement import (  # noqa: E402
    SPATIAL_MEASUREMENTS_SCHEMA,
    decode_image_bytes,
    decode_image_file,
    measure_sdsd_overexposure,
)
from src.pipeline.preprocessing import preprocess_pair  # noqa: E402
from src.pipeline.s3_range import S3RangeReader, parse_s3_uri  # noqa: E402

INVENTORY_SCHEMA = "task-135-two-source-inventory/2"
CROP_PLAN_SCHEMA = "task-135-candidate-output-crop-plan/1"
SIMILARITY_PLAN_SCHEMA = "task-135-candidate-similarity-plan/1"
TRANSLATION_PLAN_SCHEMA = "task-135-candidate-translation-plan/1"
_FRAME_NAME = re.compile(r"^(?P<number>\d+)(?P<suffix>\.[A-Za-z0-9]+)$")
_NATURAL_ID = re.compile(r"^(?:pair|video)(\d+)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure the spatial subset of Task 135 quality facts without "
            "claiming final quality-audit completion"
        )
    )
    parser.add_argument(
        "--inventory",
        action="append",
        required=True,
        type=Path,
        help="Repeat for the SDSD and DID pre-quality inventory reports",
    )
    parser.add_argument(
        "--sdsd-root",
        type=Path,
        help="Extracted SDSD directory containing indoor/ and outdoor/",
    )
    did_source = parser.add_mutually_exclusive_group()
    did_source.add_argument(
        "--did-zip", type=Path, help="Verified local DID_2k.zip archive"
    )
    did_source.add_argument(
        "--did-s3-uri",
        help="Read the verified DID ZIP directly through S3 Range GETs",
    )
    parser.add_argument(
        "--did-version-id",
        help="Required immutable S3 VersionId with --did-s3-uri",
    )
    parser.add_argument(
        "--did-expected-size",
        type=int,
        help="Required object size check with --did-s3-uri",
    )
    parser.add_argument("--profile", help="Optional boto3 profile for S3 reads")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument(
        "--dataset",
        choices=("SDSD", "DID"),
        help="Measure only one source; omit to measure both",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--crop-plan", type=Path)
    parser.add_argument("--plan-candidates-only", action="store_true")
    parser.add_argument("--similarity-plan", type=Path)
    parser.add_argument("--similarity-plan-candidates-only", action="store_true")
    parser.add_argument("--translation-plan", type=Path)
    parser.add_argument("--translation-plan-candidates-only", action="store_true")
    parser.add_argument(
        "--first-n",
        type=int,
        help="Measure only the first N canonical candidates for a smoke test",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        help="Split selected candidates deterministically across N workers",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        help="Zero-based worker index used with --shard-count",
    )
    args = parser.parse_args()
    if args.first_n is not None and args.first_n < 1:
        parser.error("--first-n must be a positive integer")
    if (args.shard_count is None) != (args.shard_index is None):
        parser.error("--shard-count and --shard-index must be used together")
    if args.shard_count is not None:
        if args.shard_count < 1:
            parser.error("--shard-count must be positive")
        if not 0 <= args.shard_index < args.shard_count:
            parser.error("--shard-index must be in [0, shard-count)")
        if args.first_n is not None:
            parser.error("--first-n cannot be combined with sharding")
    if args.plan_candidates_only and args.crop_plan is None:
        parser.error("--plan-candidates-only requires --crop-plan")
    if args.plan_candidates_only and (
        args.first_n is not None or args.shard_count is not None
    ):
        parser.error("--plan-candidates-only cannot use other selection flags")
    if args.similarity_plan_candidates_only and args.similarity_plan is None:
        parser.error("--similarity-plan-candidates-only requires --similarity-plan")
    if args.similarity_plan_candidates_only and (
        args.first_n is not None
        or args.shard_count is not None
        or args.plan_candidates_only
    ):
        parser.error(
            "--similarity-plan-candidates-only cannot use other selection flags"
        )
    if args.translation_plan_candidates_only and args.translation_plan is None:
        parser.error("--translation-plan-candidates-only requires --translation-plan")
    if args.translation_plan_candidates_only and (
        args.first_n is not None
        or args.shard_count is not None
        or args.plan_candidates_only
        or args.similarity_plan_candidates_only
    ):
        parser.error(
            "--translation-plan-candidates-only cannot use other selection flags"
        )
    requested = {args.dataset} if args.dataset else {"SDSD", "DID"}
    if "SDSD" in requested and args.sdsd_root is None:
        parser.error("--sdsd-root is required when measuring SDSD")
    if "DID" in requested and args.did_zip is None and args.did_s3_uri is None:
        parser.error("--did-zip or --did-s3-uri is required when measuring DID")
    if args.did_s3_uri is not None:
        if args.did_version_id is None or args.did_expected_size is None:
            parser.error(
                "--did-version-id and --did-expected-size are required "
                "with --did-s3-uri"
            )
        if args.did_expected_size < 1:
            parser.error("--did-expected-size must be positive")
    elif args.did_version_id is not None or args.did_expected_size is not None:
        parser.error("--did-version-id/--did-expected-size require --did-s3-uri")
    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _implementation_identity() -> list[dict[str, str]]:
    relative_paths = (
        Path("scripts/measure_spatial_quality.py"),
        Path("src/pipeline/config.py"),
        Path("src/pipeline/measurement.py"),
        Path("src/pipeline/preprocessing.py"),
        Path("src/pipeline/registration.py"),
        Path("src/pipeline/s3_range.py"),
    )
    return [
        {
            "file": relative.as_posix(),
            "sha256": _sha256(PIPELINE_ROOT / relative),
        }
        for relative in relative_paths
    ]


def _load_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return payload


def _load_crop_plan(
    path: Path | None,
    candidate_keys: frozenset[str],
) -> tuple[dict[str, float], dict[str, object] | None]:
    if path is None:
        return {}, None
    payload = _load_json(path)
    if (
        payload.get("schema_version") != CROP_PLAN_SCHEMA
        or payload.get("default_output_crop_fraction")
        != REGISTRATION_OUTPUT_CENTRAL_FRACTION
    ):
        raise ValueError(f"{path.name}: unsupported crop plan")
    rows = payload.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: crop plan has no candidates")
    planned: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: invalid crop-plan row")
        stable_key = row.get("stable_key")
        fraction = row.get("output_crop_fraction")
        if (
            not isinstance(stable_key, str)
            or stable_key not in candidate_keys
            or stable_key in planned
            or fraction not in REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS
            or fraction == REGISTRATION_OUTPUT_CENTRAL_FRACTION
        ):
            raise ValueError(f"{path.name}: invalid crop-plan candidate")
        planned[stable_key] = float(fraction)
    if payload.get("candidate_count") != len(planned):
        raise ValueError(f"{path.name}: crop-plan count does not reconcile")
    return planned, {
        "file": path.name,
        "sha256": _sha256(path),
        "candidate_count": len(planned),
    }


def _load_similarity_plan(
    path: Path | None,
    candidate_keys: frozenset[str],
) -> tuple[dict[str, frozenset[int]], dict[str, object] | None]:
    if path is None:
        return {}, None
    payload = _load_json(path)
    if payload.get("schema_version") != SIMILARITY_PLAN_SCHEMA:
        raise ValueError(f"{path.name}: unsupported similarity plan")
    rows = payload.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: similarity plan has no candidates")
    planned: dict[str, frozenset[int]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: invalid similarity-plan row")
        stable_key = row.get("stable_key")
        offsets = row.get("frame_offsets")
        if (
            not isinstance(stable_key, str)
            or stable_key not in candidate_keys
            or stable_key in planned
            or not isinstance(offsets, list)
            or not offsets
            or any(
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < WINDOW_FRAMES
                for offset in offsets
            )
            or offsets != sorted(set(offsets))
        ):
            raise ValueError(f"{path.name}: invalid similarity-plan candidate")
        planned[stable_key] = frozenset(offsets)
    if payload.get("candidate_count") != len(planned):
        raise ValueError(f"{path.name}: similarity-plan count does not reconcile")
    return planned, {
        "file": path.name,
        "sha256": _sha256(path),
        "candidate_count": len(planned),
        "frame_count": sum(len(offsets) for offsets in planned.values()),
    }


def _load_translation_plan(
    path: Path | None,
    candidate_keys: frozenset[str],
) -> tuple[dict[str, frozenset[int]], dict[str, object] | None]:
    if path is None:
        return {}, None
    payload = _load_json(path)
    if payload.get("schema_version") != TRANSLATION_PLAN_SCHEMA:
        raise ValueError(f"{path.name}: unsupported translation plan")
    rows = payload.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path.name}: translation plan has no candidates")
    planned: dict[str, frozenset[int]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}: invalid translation-plan row")
        stable_key = row.get("stable_key")
        offsets = row.get("frame_offsets")
        if (
            not isinstance(stable_key, str)
            or stable_key not in candidate_keys
            or stable_key in planned
            or not isinstance(offsets, list)
            or not offsets
            or any(
                isinstance(offset, bool)
                or not isinstance(offset, int)
                or not 0 <= offset < WINDOW_FRAMES
                for offset in offsets
            )
            or offsets != sorted(set(offsets))
        ):
            raise ValueError(f"{path.name}: invalid translation-plan candidate")
        planned[stable_key] = frozenset(offsets)
    if payload.get("candidate_count") != len(planned):
        raise ValueError(f"{path.name}: translation-plan count does not reconcile")
    return planned, {
        "file": path.name,
        "sha256": _sha256(path),
        "candidate_count": len(planned),
        "frame_count": sum(len(offsets) for offsets in planned.values()),
    }


def _pair_number(value: object) -> tuple[int, str]:
    if not isinstance(value, str):
        raise ValueError("candidate pair_id must be a string")
    match = _NATURAL_ID.fullmatch(value)
    if match is None:
        return (2**31 - 1, value)
    return (int(match.group(1)), value)


def _candidate_order(candidate: dict[str, object]) -> tuple[object, ...]:
    return (
        {"SDSD": 0, "DID": 1}.get(candidate.get("dataset"), 99),
        candidate.get("stratum"),
        {"train": 0, "test": 1}.get(candidate.get("split"), 99),
        _pair_number(candidate.get("pair_id")),
        candidate.get("input_start_frame"),
    )


def _validated_member(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty member name")
    member = PurePosixPath(value)
    if member.is_absolute() or ".." in member.parts or "." in member.parts:
        raise ValueError(f"{label} must be a safe relative member name")
    return member.as_posix()


def _validate_candidate(candidate: dict[str, object]) -> None:
    stable_key = candidate.get("stable_key")
    if not isinstance(stable_key, str) or not stable_key:
        raise ValueError("candidate stable_key must be a non-empty string")
    if candidate.get("dataset") not in {"SDSD", "DID"}:
        raise ValueError(f"{stable_key}: unsupported dataset")
    if candidate.get("num_frames") != WINDOW_FRAMES:
        raise ValueError(f"{stable_key}: candidate must contain {WINDOW_FRAMES} frames")
    for role in ("input", "target"):
        start = candidate.get(f"{role}_start_frame")
        end = candidate.get(f"{role}_end_frame")
        first = _validated_member(
            candidate.get(f"first_{role}_frame_name"),
            label=f"{stable_key}: first {role} member",
        )
        last = _validated_member(
            candidate.get(f"last_{role}_frame_name"),
            label=f"{stable_key}: last {role} member",
        )
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or end - start + 1 != WINDOW_FRAMES
        ):
            raise ValueError(f"{stable_key}: invalid {role} frame range")
        first_path = PurePosixPath(first)
        last_path = PurePosixPath(last)
        first_match = _FRAME_NAME.fullmatch(first_path.name)
        last_match = _FRAME_NAME.fullmatch(last_path.name)
        if (
            first_match is None
            or last_match is None
            or first_path.parent != last_path.parent
            or first_match.group("suffix").lower() != last_match.group("suffix").lower()
            or int(first_match.group("number")) != start
            or int(last_match.group("number")) != end
        ):
            raise ValueError(
                f"{stable_key}: {role} member names do not match frame range"
            )


def _load_candidates(
    paths: list[Path],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    observed_datasets: set[str] = set()
    candidates: list[dict[str, object]] = []
    identities: list[dict[str, object]] = []
    for path in paths:
        payload = _load_json(path)
        if payload.get("schema_version") != INVENTORY_SCHEMA:
            raise ValueError(f"{path.name}: unsupported inventory schema")
        rows = payload.get("candidates")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path.name}: inventory has no candidates")
        datasets = {row.get("dataset") for row in rows if isinstance(row, dict)}
        if len(datasets) != 1:
            raise ValueError(f"{path.name}: inventory must contain one dataset")
        dataset = next(iter(datasets))
        if dataset not in {"SDSD", "DID"} or dataset in observed_datasets:
            raise ValueError(f"{path.name}: duplicate or unsupported dataset")
        observed_datasets.add(dataset)
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: candidate must be an object")
            _validate_candidate(row)
            candidates.append(row)
        identities.append(
            {
                "dataset": dataset,
                "file": path.name,
                "sha256": _sha256(path),
                "candidate_count": len(rows),
            }
        )
    if observed_datasets != {"SDSD", "DID"}:
        raise ValueError("inventories must cover exactly SDSD and DID")
    candidates.sort(key=_candidate_order)
    keys = [str(candidate["stable_key"]) for candidate in candidates]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate candidate stable_key")
    identities.sort(key=lambda item: {"SDSD": 0, "DID": 1}.get(item["dataset"], 99))
    return candidates, identities


def _frame_member(candidate: dict[str, object], role: str, frame_offset: int) -> str:
    first = PurePosixPath(str(candidate[f"first_{role}_frame_name"]))
    match = _FRAME_NAME.fullmatch(first.name)
    if match is None:  # guarded by _validate_candidate
        raise AssertionError("validated member no longer matches")
    frame_number = int(candidate[f"{role}_start_frame"]) + frame_offset
    width = len(match.group("number"))
    return (
        first.parent / f"{frame_number:0{width}d}{match.group('suffix')}"
    ).as_posix()


def _sdsd_relative_member(member: str) -> str:
    path = PurePosixPath(member)
    if not path.parts or path.parts[0] != "SDSD":
        raise ValueError(f"unexpected SDSD member name: {member}")
    return PurePosixPath(*path.parts[1:]).as_posix()


def _decode_pair(
    candidate: dict[str, object],
    frame_offset: int,
    *,
    sdsd_root: Path | None,
    did_archive: zipfile.ZipFile | None,
    did_name_counts: Counter[str],
) -> tuple[np.ndarray | None, np.ndarray | None, str, str, list[str]]:
    dataset = str(candidate["dataset"])
    input_member = _frame_member(candidate, "input", frame_offset)
    target_member = _frame_member(candidate, "target", frame_offset)
    errors: list[str] = []

    def decode_sdsd(member: str, role: str) -> np.ndarray | None:
        try:
            if sdsd_root is None:
                raise ValueError("SDSD source is unavailable")
            relative = PurePosixPath(_sdsd_relative_member(member))
            paths = [sdsd_root / relative]
            if len(relative.parts) >= 2 and relative.parts[1] == "input":
                paths.append(
                    sdsd_root
                    / PurePosixPath(relative.parts[0], "LQ", *relative.parts[2:])
                )
            existing = [path for path in paths if path.is_file()]
            if len(existing) != 1:
                raise ValueError("missing or ambiguous SDSD member")
            return decode_image_file(existing[0])
        except (OSError, ValueError):
            errors.append(f"{role}_decode_failed")
            return None

    def decode_did(member: str, role: str) -> np.ndarray | None:
        try:
            if did_archive is None:
                raise ValueError("DID source is unavailable")
            if did_name_counts[member] != 1:
                raise ValueError("missing or duplicate DID member")
            return decode_image_bytes(
                did_archive.read(member), label=PurePosixPath(member).name
            )
        except (KeyError, OSError, ValueError, zipfile.BadZipFile):
            errors.append(f"{role}_decode_failed")
            return None

    decoder: Callable[[str, str], np.ndarray | None]
    decoder = decode_sdsd if dataset == "SDSD" else decode_did
    return (
        decoder(input_member, "input"),
        decoder(target_member, "target"),
        input_member,
        target_member,
        errors,
    )


def _measure_frame(
    candidate: dict[str, object],
    frame_offset: int,
    *,
    sdsd_root: Path | None,
    did_archive: zipfile.ZipFile | None,
    did_name_counts: Counter[str],
    output_crop_fraction: float,
    allow_similarity: bool,
    allow_translation: bool,
) -> dict[str, object]:
    (
        input_image,
        target_image,
        input_member,
        target_member,
        errors,
    ) = _decode_pair(
        candidate,
        frame_offset,
        sdsd_root=sdsd_root,
        did_archive=did_archive,
        did_name_counts=did_name_counts,
    )
    input_ok = input_image is not None
    target_ok = target_image is not None
    geometry_match: bool | None = None
    identical: bool | None = None
    alignment_fields: dict[str, object] = {
        "global_displacement_px": None,
        "global_phase_response": None,
        "local_median_displacement_px": None,
        "local_p95_displacement_px": None,
        "textured_cell_count": 0,
        "textured_quadrant_count": 0,
        "analysis_scale": None,
        "preprocessing_method": None,
        "output_width": None,
        "output_height": None,
        "registration_attempted": False,
        "registration_error": None,
        "registration_safety_violations": [],
        "registration_displacement_median_px": None,
        "registration_displacement_p95_px": None,
        "registration_displacement_max_px": None,
        "registration_feature_match_count": None,
        "registration_homography_inlier_count": None,
        "registration_homography_inlier_fraction": None,
    }
    if input_ok and target_ok:
        geometry_match = input_image.shape == target_image.shape
        if geometry_match:
            identical = bool(np.array_equal(input_image, target_image))
            preprocessed = preprocess_pair(
                input_image,
                target_image,
                output_crop_fraction=output_crop_fraction,
                allow_similarity=allow_similarity,
                allow_translation=allow_translation,
            )
            alignment = preprocessed.output_alignment
            registration = preprocessed.attempted_registration
            alignment_fields = {
                "global_displacement_px": alignment.global_displacement_px,
                "global_phase_response": alignment.global_phase_response,
                "local_median_displacement_px": (
                    alignment.local_median_displacement_px
                ),
                "local_p95_displacement_px": (alignment.local_p95_displacement_px),
                "textured_cell_count": alignment.textured_cell_count,
                "textured_quadrant_count": (alignment.textured_quadrant_count),
                "analysis_scale": alignment.analysis_scale,
                "preprocessing_method": preprocessed.method,
                "output_width": preprocessed.input_bgr.shape[1],
                "output_height": preprocessed.input_bgr.shape[0],
                "registration_attempted": (
                    registration is not None
                    or preprocessed.registration_error is not None
                ),
                "registration_error": preprocessed.registration_error,
                "registration_safety_violations": list(
                    preprocessed.safety_violations
                ),
                "registration_displacement_median_px": (
                    registration.displacement_median_px
                    if registration is not None
                    else None
                ),
                "registration_displacement_p95_px": (
                    registration.displacement_p95_px
                    if registration is not None
                    else None
                ),
                "registration_displacement_max_px": (
                    registration.displacement_max_px
                    if registration is not None
                    else None
                ),
                "registration_feature_match_count": (
                    registration.feature_match_count
                    if registration is not None
                    else None
                ),
                "registration_homography_inlier_count": (
                    registration.homography_inlier_count
                    if registration is not None
                    else None
                ),
                "registration_homography_inlier_fraction": (
                    registration.homography_inlier_fraction
                    if registration is not None
                    else None
                ),
            }
        else:
            errors.append("geometry_mismatch")
    exposure_fields: dict[str, object] = {
        "sdsd_clipped_rgb_fraction": None,
        "sdsd_largest_clipped_component_fraction": None,
        "sdsd_analyzed_pixel_count": None,
    }
    if candidate["dataset"] == "SDSD" and target_ok:
        exposure = measure_sdsd_overexposure(target_image)
        exposure_fields = {
            "sdsd_clipped_rgb_fraction": exposure.clipped_rgb_fraction,
            "sdsd_largest_clipped_component_fraction": (
                exposure.largest_clipped_component_fraction
            ),
            "sdsd_analyzed_pixel_count": exposure.analyzed_pixel_count,
        }
    return {
        "candidate_key": candidate["stable_key"],
        "frame_offset": frame_offset,
        "dataset": candidate["dataset"],
        "input_member": input_member,
        "target_member": target_member,
        "output_crop_fraction": output_crop_fraction,
        "input_decode_ok": input_ok,
        "target_decode_ok": target_ok,
        "decode_ok": input_ok and target_ok,
        "geometry_match": geometry_match,
        "input_target_identical": identical,
        **alignment_fields,
        **exposure_fields,
        "error_codes": errors,
    }


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = (
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != serialized:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
        temporary_path.unlink()
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    args = parse_args()
    candidates, inventory_identities = _load_candidates(args.inventory)
    crop_plan, crop_plan_identity = _load_crop_plan(
        args.crop_plan,
        frozenset(str(row["stable_key"]) for row in candidates),
    )
    similarity_plan, similarity_plan_identity = _load_similarity_plan(
        args.similarity_plan,
        frozenset(str(row["stable_key"]) for row in candidates),
    )
    translation_plan, translation_plan_identity = _load_translation_plan(
        args.translation_plan,
        frozenset(str(row["stable_key"]) for row in candidates),
    )
    overlapping_frames = sorted(
        (stable_key, frame_offset)
        for stable_key in set(similarity_plan) & set(translation_plan)
        for frame_offset in similarity_plan[stable_key]
        & translation_plan[stable_key]
    )
    if overlapping_frames:
        raise ValueError(
            "similarity and translation plans overlap at "
            f"{overlapping_frames[0][0]}/{overlapping_frames[0][1]}"
        )
    inventory_candidate_count = len(candidates)
    requested_datasets = {args.dataset} if args.dataset else {"SDSD", "DID"}
    dataset_candidates = [
        row for row in candidates if row["dataset"] in requested_datasets
    ]
    selected = dataset_candidates
    if args.plan_candidates_only:
        requested_candidate_keys = {
            str(row["stable_key"]) for row in dataset_candidates
        }
        requested_crop_plan = {
            stable_key: fraction
            for stable_key, fraction in crop_plan.items()
            if stable_key in requested_candidate_keys
        }
        selected = [
            row
            for row in dataset_candidates
            if row["stable_key"] in requested_crop_plan
        ]
        if not selected:
            raise ValueError("crop plan has no candidates in selected dataset")
    elif args.similarity_plan_candidates_only:
        selected = [
            row
            for row in dataset_candidates
            if row["stable_key"] in similarity_plan
        ]
        if not selected:
            raise ValueError("similarity plan has no candidates in selected dataset")
    elif args.translation_plan_candidates_only:
        selected = [
            row
            for row in dataset_candidates
            if row["stable_key"] in translation_plan
        ]
        if not selected:
            raise ValueError("translation plan has no candidates in selected dataset")
    elif args.shard_count is not None:
        selected = [
            row
            for index, row in enumerate(dataset_candidates)
            if index % args.shard_count == args.shard_index
        ]
    elif args.first_n:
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
        for candidate_index, candidate in enumerate(selected, start=1):
            for frame_offset in range(WINDOW_FRAMES):
                measurements.append(
                    _measure_frame(
                        candidate,
                        frame_offset,
                        sdsd_root=args.sdsd_root,
                        did_archive=did_archive,
                        did_name_counts=did_name_counts,
                        output_crop_fraction=crop_plan.get(
                            str(candidate["stable_key"]),
                            REGISTRATION_OUTPUT_CENTRAL_FRACTION,
                        ),
                        allow_similarity=frame_offset
                        in similarity_plan.get(
                            str(candidate["stable_key"]), frozenset()
                        ),
                        allow_translation=frame_offset
                        in translation_plan.get(
                            str(candidate["stable_key"]), frozenset()
                        ),
                    )
                )
            if candidate_index % 25 == 0:
                print(
                    f"measured {candidate_index}/{len(selected)} candidates",
                    file=sys.stderr,
                )
    decode_failure_count = sum(not bool(row["decode_ok"]) for row in measurements)
    geometry_mismatch_count = sum(
        row["geometry_match"] is False for row in measurements
    )
    report: dict[str, object] = {
        "schema_version": SPATIAL_MEASUREMENTS_SCHEMA,
        "coverage_complete_for_selected_candidates": (
            len(measurements) == len(selected) * WINDOW_FRAMES
        ),
        "covers_full_inventory": len(selected) == inventory_candidate_count,
        "covers_selected_datasets": (len(selected) == len(dataset_candidates)),
        "selected_datasets": sorted(requested_datasets),
        "selection": {
            "first_n": args.first_n,
            "shard_count": args.shard_count,
            "shard_index": args.shard_index,
            "plan_candidates_only": args.plan_candidates_only,
            "similarity_plan_candidates_only": (
                args.similarity_plan_candidates_only
            ),
            "translation_plan_candidates_only": (
                args.translation_plan_candidates_only
            ),
        },
        "final_quality_metrics_complete": False,
        "unmeasured_final_quality_fields": [
            "temporal_offset_frames",
            "temporal_alignment_indeterminate",
            "hard_cut_detected",
            "mixed_scene_detected",
            "did_lens_contamination",
            "privacy",
        ],
        "method": {
            "preprocessing": (
                "candidate_crop_then_identity_else_safe_passing_homography_"
                "then_plan_gated_similarity_or_translation"
            ),
            "default_output_crop_fraction": (
                REGISTRATION_OUTPUT_CENTRAL_FRACTION
            ),
            "allowed_output_crop_fractions": list(
                REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS
            ),
            "central_fraction": ALIGNMENT_ANALYSIS_CENTRAL_FRACTION,
            "maximum_analysis_dimension": ALIGNMENT_ANALYSIS_MAX_DIMENSION,
            "local_grid_rows": ALIGNMENT_LOCAL_GRID_ROWS,
            "local_grid_columns": ALIGNMENT_LOCAL_GRID_COLUMNS,
            "texture_gradient_rms_min": (ALIGNMENT_TEXTURE_GRADIENT_RMS_MIN),
            "phase_response_min": ALIGNMENT_PHASE_RESPONSE_MIN,
            "sdsd_clipped_rgb_threshold": SDSD_CLIPPED_RGB_THRESHOLD,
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
            "crop_plan": crop_plan_identity,
            "similarity_plan": similarity_plan_identity,
            "translation_plan": translation_plan_identity,
            "sdsd_directory_name": (
                args.sdsd_root.name if args.sdsd_root is not None else None
            ),
            "did_archive": did_input,
        },
        "inventory_candidate_count": inventory_candidate_count,
        "selected_dataset_candidate_count": len(dataset_candidates),
        "measured_candidate_count": len(selected),
        "measured_frame_pair_count": len(measurements),
        "decode_failure_frame_pair_count": decode_failure_count,
        "geometry_mismatch_frame_pair_count": geometry_mismatch_count,
        "measurements": measurements,
    }
    _safe_write(args.output, report)
    print(
        json.dumps(
            {
                "schema_version": SPATIAL_MEASUREMENTS_SCHEMA,
                "covers_full_inventory": report["covers_full_inventory"],
                "covers_selected_datasets": report["covers_selected_datasets"],
                "selected_datasets": report["selected_datasets"],
                "measured_candidate_count": len(selected),
                "measured_frame_pair_count": len(measurements),
                "decode_failure_frame_pair_count": decode_failure_count,
                "geometry_mismatch_frame_pair_count": (geometry_mismatch_count),
                "output": args.output.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
