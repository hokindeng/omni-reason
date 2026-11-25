#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import validate_metadata_set, validate_sample
from core.sample import REFERENCE_PATH
from src.pipeline.config import PROMPT, TASK_ID, TASK_NAME


def canonical_digest(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_record(root: Path, relative: str) -> dict[str, object]:
    path = root / relative
    return {
        "path": relative,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def verify_preserved_scene(directory: Path) -> None:
    source = cv2.VideoCapture(str(directory / "input_video.mp4"))
    target = cv2.VideoCapture(str(directory / "target_video.mp4"))
    frames = 0
    try:
        while True:
            input_ok, input_frame = source.read()
            target_ok, target_frame = target.read()
            if input_ok != target_ok:
                raise ValueError(f"Input/Target decode length drift: {directory.name}")
            if not input_ok:
                break
            difference = np.abs(
                input_frame[:-78].astype(np.int16)
                - target_frame[:-78].astype(np.int16)
            )
            # Input and Target are encoded independently with the same H.264
            # settings, so allow only the small bounded codec drift observed
            # above the intentionally changed panel rows.
            if float(difference.mean()) > 2.0 or int(difference.max()) > 70:
                raise ValueError(f"Target changes scene above panel: {directory.name}")
            frames += 1
    finally:
        source.release()
        target.release()
    if frames == 0:
        raise ValueError(f"decoded no aligned frames: {directory.name}")


def verify_static_reference_panel(directory: Path) -> None:
    capture = cv2.VideoCapture(str(directory / REFERENCE_PATH))
    first_panel = None
    frames = 0
    largest_mean_delta = 0.0
    largest_pixel_delta = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            panel = frame[-78:].copy()
            if first_panel is None:
                first_panel = panel
            else:
                difference = np.abs(
                    panel.astype(np.int16) - first_panel.astype(np.int16)
                )
                largest_mean_delta = max(
                    largest_mean_delta, float(difference.mean())
                )
                largest_pixel_delta = max(
                    largest_pixel_delta, int(difference.max())
                )
            frames += 1
    finally:
        capture.release()
    if frames == 0:
        raise ValueError(f"decoded no Reference frames: {directory.name}")
    # H.264 may introduce tiny frame-local quantization differences even though
    # the pre-encode legend is byte-identical on every frame.
    if largest_mean_delta > 1.0 or largest_pixel_delta > 48:
        raise ValueError(
            f"Reference panel is not static: {directory.name} "
            f"mean_delta={largest_mean_delta:.4f} max_delta={largest_pixel_delta}"
        )


def compare_tree(primary: Path, comparison: Path) -> None:
    primary_files = {
        path.relative_to(primary).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in primary.rglob("*")
        if path.is_file()
    }
    comparison_files = {
        path.relative_to(comparison).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in comparison.rglob("*")
        if path.is_file()
    }
    if primary_files != comparison_files:
        raise ValueError("independent generation is not byte-identical")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Task 439 five-part RV2V outputs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--comparison-dir", type=Path)
    parser.add_argument("--resume-verified", action="store_true")
    args = parser.parse_args()
    directories = sorted(path for path in args.output_dir.iterdir() if path.is_dir())
    if args.expected_count is not None and len(directories) != args.expected_count:
        raise ValueError(
            f"expected {args.expected_count} samples, found {len(directories)}"
        )
    metadata = [validate_sample(path, args.expected_commit) for path in directories]
    validate_metadata_set(
        [path / "metadata.json" for path in directories],
        expected_commit=args.expected_commit,
    )
    expected_prompt = PROMPT.rstrip() + "\n"
    if any(
        (path / "prompt.txt").read_text(encoding="utf-8") != expected_prompt
        for path in directories
    ):
        raise ValueError("Prompt drift")
    fingerprints = [item["identity"]["sample_fingerprint"] for item in metadata]
    sources = [item["source"]["sample_id"] for item in metadata]
    video_hashes = [item["optional"]["source_video_sha256"] for item in metadata]
    if (
        len(set(fingerprints)) != len(fingerprints)
        or len(set(sources)) != len(sources)
        or len(set(video_hashes)) != len(video_hashes)
    ):
        raise ValueError("duplicate sample/source/video identity")
    if any(
        item["optional"]["source_member_path_sha256"]
        == item["optional"]["reference_source_member_path_sha256"]
        for item in metadata
    ):
        raise ValueError("query/reference self-pair detected")
    if any(
        item["optional"]["receiver_id"]
        != item["optional"]["reference_receiver_id"]
        for item in metadata
    ):
        raise ValueError("query/reference receiver mismatch")
    if any(
        item["optional"].get("reference_panel_mode")
        != "static_four_class_legend_no_active_status"
        for item in metadata
    ):
        raise ValueError("Reference panel mode is not the fixed four-class legend")
    for directory in directories:
        if hashlib.sha256((directory / REFERENCE_PATH).read_bytes()).digest() == hashlib.sha256(
            (directory / "target_video.mp4").read_bytes()
        ).digest():
            raise ValueError(f"Reference and Target bytes match: {directory.name}")
        verify_preserved_scene(directory)
        verify_static_reference_panel(directory)
    if args.comparison_dir:
        compare_tree(args.output_dir, args.comparison_dir)

    relative_files = (
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
        REFERENCE_PATH,
    )
    samples = []
    for directory, item in zip(directories, metadata):
        optional = item["optional"]
        samples.append({
            "sample_id": directory.name,
            "public_source_id": item["source"]["sample_id"],
            "cup_id": optional["cup_id"],
            "receiver_id": optional["receiver_id"],
            "maximum_overflow_status": optional["maximum_overflow_status"],
            "maximum_receiver_fill_fraction": optional[
                "maximum_receiver_fill_fraction"
            ],
            "reference_public_source_id": optional["reference_source_sample_id"],
            "reference_receiver_id": optional["reference_receiver_id"],
            "reference_maximum_overflow_status": optional[
                "reference_maximum_overflow_status"
            ],
            "objects": [file_record(directory, name) for name in relative_files],
        })
    selection_identity = [
        {
            "sample_id": item["sample_id"],
            "reference_public_source_id": item["reference_public_source_id"],
        }
        for item in samples
    ]
    payload_bytes = sum(
        int(record["bytes"])
        for sample in samples
        for record in sample["objects"]
    )
    checks = {
        "metadata_1_0": "PASS",
        "five_part_contract": "PASS",
        "media_decode": "PASS",
        "input_target_alignment": "PASS",
        "status_semantics": "PASS",
        "reference_pairing": "PASS",
        "reference_static_four_class_legend": "PASS",
        "privacy_and_no_masking": "PASS",
        "byte_determinism": "PASS" if args.comparison_dir else "NOT_RUN",
        "resume_no_overwrite": "PASS" if args.resume_verified else "NOT_RUN",
    }
    if any(value != "PASS" for value in checks.values()):
        raise ValueError("formal audit requires comparison and resume verification")
    result = {
        "schema_version": "task439-gate-b-validation-audit/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline_commit": args.expected_commit,
        "selection_sha256": canonical_digest(selection_identity),
        "sample_count": len(directories),
        "core_object_count": 4 * len(directories),
        "reference_object_count": len(directories),
        "payload_object_count": 5 * len(directories),
        "payload_bytes": payload_bytes,
        "unique_fingerprints": len(set(fingerprints)),
        "cup_counts": dict(
            sorted(Counter(item["optional"]["cup_id"] for item in metadata).items())
        ),
        "receiver_counts": dict(
            sorted(
                Counter(item["optional"]["receiver_id"] for item in metadata).items()
            )
        ),
        "overflow_status_counts": dict(
            sorted(
                Counter(
                    item["optional"]["maximum_overflow_status"] for item in metadata
                ).items()
            )
        ),
        "maximum_receiver_fill_fraction": max(
            item["optional"]["maximum_receiver_fill_fraction"] for item in metadata
        ),
        "reference_pairing_rule_valid": True,
        "overflow_is_capacity_exceedance_estimate": all(
            item["optional"]["overflow_is_capacity_exceedance_estimate"] is True
            for item in metadata
        ),
        "render_time_redaction_applied": False,
        "checks": checks,
        "samples": samples,
        "audit_sha256": "",
    }
    result["audit_sha256"] = canonical_digest(
        {key: value for key, value in result.items() if key != "audit_sha256"}
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
