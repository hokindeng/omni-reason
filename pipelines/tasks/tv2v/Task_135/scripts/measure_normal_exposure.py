#!/usr/bin/env python3
"""Measure whether every otherwise-eligible Task 135 Target visibly lifts exposure."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.pipeline.config import WINDOW_FRAMES  # noqa: E402
from src.pipeline.exposure import (  # noqa: E402
    NORMAL_EXPOSURE_MEASUREMENTS_SCHEMA,
    CandidateExposureEvaluation,
    FrameExposureMeasurement,
    measure_mean_luma,
    normal_exposure_thresholds,
)
from src.pipeline.generation_source import (  # noqa: E402
    GenerationCandidate,
    PublisherFrameReader,
    load_generation_catalogue,
)
from src.pipeline.registration import common_output_crop  # noqa: E402
from src.pipeline.quality import BASE_QUALITY_REPORT_SCHEMA  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure all 60 frames of every candidate that passed the prior "
            "Task 135 quality report"
        )
    )
    parser.add_argument("--inventory", action="append", required=True, type=Path)
    parser.add_argument(
        "--base-quality-dispositions", required=True, type=Path
    )
    parser.add_argument("--sdsd-root", required=True, type=Path)
    did_source = parser.add_mutually_exclusive_group(required=True)
    did_source.add_argument("--did-zip", type=Path)
    did_source.add_argument("--did-s3-uri")
    parser.add_argument("--did-version-id")
    parser.add_argument("--did-expected-size", type=int)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(args.inventory) != 2:
        parser.error("exactly two --inventory files are required")
    if not args.sdsd_root.is_dir():
        parser.error("--sdsd-root must be an existing directory")
    if args.did_zip is not None:
        if not args.did_zip.is_file():
            parser.error("--did-zip must be an existing file")
        if args.did_version_id is not None or args.did_expected_size is not None:
            parser.error("DID S3 identity fields cannot accompany --did-zip")
    elif (
        not args.did_version_id
        or args.did_expected_size is None
        or args.did_expected_size < 1
    ):
        parser.error(
            "--did-version-id and positive --did-expected-size are required "
            "with --did-s3-uri"
        )
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _implementation_identity() -> list[dict[str, str]]:
    relative_paths = (
        Path("scripts/measure_normal_exposure.py"),
        Path("src/pipeline/config.py"),
        Path("src/pipeline/exposure.py"),
        Path("src/pipeline/generation_source.py"),
        Path("src/pipeline/quality.py"),
        Path("src/pipeline/registration.py"),
        Path("src/pipeline/s3_range.py"),
    )
    return [
        {
            "file": path.as_posix(),
            "sha256": _sha256(PIPELINE_ROOT / path),
        }
        for path in relative_paths
    ]


def _safe_write(path: Path, payload: dict[str, object]) -> None:
    serialized = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != serialized:
            raise FileExistsError(f"refusing to overwrite different report: {path}")
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        temporary.unlink()
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _measure_candidate(
    reader: PublisherFrameReader,
    candidate: GenerationCandidate,
) -> CandidateExposureEvaluation:
    # Reading each role sequentially preserves ZIP range locality for DID.
    role_lumas: dict[str, list[float]] = {}
    for role in ("input", "target"):
        values: list[float] = []
        for offset in range(WINDOW_FRAMES):
            frame = reader.decode_source_frame(candidate, role, offset)
            cropped = common_output_crop(frame, candidate.output_crop_fraction)
            values.append(measure_mean_luma(cropped))
        role_lumas[role] = values
    return CandidateExposureEvaluation.from_frames(
        candidate.stable_key,
        (
            FrameExposureMeasurement(
                frame_offset=offset,
                input_mean_luma=role_lumas["input"][offset],
                target_mean_luma=role_lumas["target"][offset],
            )
            for offset in range(WINDOW_FRAMES)
        ),
    )


def main() -> int:
    args = parse_args()
    catalogue = load_generation_catalogue(
        tuple(args.inventory),
        args.base_quality_dispositions,
        quality_report_schema=BASE_QUALITY_REPORT_SCHEMA,
    )
    measurements: list[CandidateExposureEvaluation] = []
    with PublisherFrameReader(
        sdsd_root=args.sdsd_root,
        did_zip=args.did_zip,
        did_s3_uri=args.did_s3_uri,
        did_version_id=args.did_version_id,
        did_expected_size=args.did_expected_size,
        profile=args.profile,
        region=args.region,
    ) as reader:
        for ordinal, candidate in enumerate(catalogue.candidates, start=1):
            measurements.append(_measure_candidate(reader, candidate))
            if ordinal % args.progress_every == 0:
                print(
                    f"measured {ordinal}/{len(catalogue.candidates)} candidates",
                    file=sys.stderr,
                    flush=True,
                )
    pass_count = sum(item.passes for item in measurements)
    failed = sorted(item.stable_key for item in measurements if not item.passes)
    payload: dict[str, object] = {
        "schema_version": NORMAL_EXPOSURE_MEASUREMENTS_SCHEMA,
        "complete": True,
        "measurement_domain": (
            "publisher_pair_after_shared_candidate_crop_before_target_registration"
        ),
        "implementation": _implementation_identity(),
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv_python_headless": importlib.metadata.version(
                "opencv-python-headless"
            ),
            "opencv_runtime": cv2.__version__,
        },
        "thresholds": normal_exposure_thresholds(),
        "inputs": {
            "base_quality_dispositions": {
                "file": args.base_quality_dispositions.name,
                "sha256": _sha256(args.base_quality_dispositions),
                "schema_version": BASE_QUALITY_REPORT_SCHEMA,
                "eligible_candidate_count": len(catalogue.candidates),
            },
            "inventories": [
                {"file": path.name, "sha256": _sha256(path)}
                for path in args.inventory
            ],
            "sdsd_root": {
                "kind": "verified_extracted_tree",
                "path_name": args.sdsd_root.name,
            },
            "did": (
                {
                    "kind": "verified_local_zip",
                    "archive_name": args.did_zip.name,
                    "archive_size_bytes": args.did_zip.stat().st_size,
                }
                if args.did_zip is not None
                else {
                    "kind": "immutable_s3_range",
                    "uri": args.did_s3_uri,
                    "version_id": args.did_version_id,
                    "archive_size_bytes": args.did_expected_size,
                }
            ),
        },
        "measured_candidate_count": len(measurements),
        "measured_frame_pair_count": len(measurements) * WINDOW_FRAMES,
        "passing_candidate_count": pass_count,
        "failing_candidate_count": len(measurements) - pass_count,
        "failing_candidate_keys": failed,
        "candidates": [
            {
                **measurement.to_dict(),
                "output_crop_fraction": candidate.output_crop_fraction,
            }
            for candidate, measurement in zip(catalogue.candidates, measurements)
        ],
    }
    _safe_write(args.output, payload)
    print(
        json.dumps(
            {
                "schema_version": NORMAL_EXPOSURE_MEASUREMENTS_SCHEMA,
                "complete": True,
                "measured_candidate_count": len(measurements),
                "passing_candidate_count": pass_count,
                "failing_candidate_count": len(measurements) - pass_count,
                "failing_candidate_keys": failed,
                "output": str(args.output),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
