#!/usr/bin/env python3
"""Independently audit and reproduce Task_454 Gate B outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import boto3
import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import FULL_COMMIT, validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    CAMERA_DATASET,
    INPUT_FRAMES,
    RAW_MANIFEST_VERSION_ID,
    SOURCE_TO_OUTPUT_TRANSFORM,
)
from src.pipeline.pipeline import (  # noqa: E402
    decode_video,
    decoded_psnr,
    file_inventory,
    generate_sample,
    load_and_validate_raw_manifest,
    load_selection,
    open_source,
    resolve_ffmpeg,
    sha256_file,
    stage_sources,
    validate_selection_against_manifest,
)


def write_new_or_exact(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise FileExistsError(f"refusing to overwrite different audit: {path}")
    with path.open("xb") as handle:
        handle.write(payload)


def frame_hashes(frames: np.ndarray) -> list[str]:
    return [hashlib.sha256(frame.tobytes(order="C")).hexdigest() for frame in frames]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection",
        type=Path,
        default=PIPELINE_ROOT / "verification/gate_b_selection.json",
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--reproduction-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ffmpeg")
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")

    selection_path = args.selection.resolve()
    selections = load_selection(selection_path)
    s3 = boto3.client("s3", region_name="us-east-2")
    manifest = load_and_validate_raw_manifest(s3)
    validate_selection_against_manifest(selections, manifest)
    staged = stage_sources(selections, cache_root=args.cache_root.resolve(), s3=s3)
    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    sample_root = args.sample_root.resolve()
    observed_ids = sorted(
        item.name
        for item in sample_root.iterdir()
        if item.is_dir() and not item.name.startswith(".")
    )
    expected_ids = sorted(selection.sample_id for selection in selections)
    if observed_ids != expected_ids:
        raise ValueError("sample-root identities differ from the Gate B selection")

    reproduction_root = args.reproduction_root.resolve()
    if reproduction_root.exists():
        if any(reproduction_root.iterdir()):
            raise ValueError("reproduction-root must start empty")
    else:
        reproduction_root.mkdir(parents=True)

    results: list[dict[str, Any]] = []
    fingerprints: set[str] = set()
    prompts: set[str] = set()
    suite_counts: Counter[str] = Counter()
    minimum_psnr = float("inf")
    for selection in selections:
        sample_dir = sample_root / selection.sample_id
        before_resume = file_inventory(sample_dir)
        generate_sample(
            selection,
            hdf5_path=staged[selection.source_path],
            output_root=sample_root,
            commit=args.expected_commit,
            ffmpeg=ffmpeg,
        )
        if file_inventory(sample_dir) != before_resume:
            raise ValueError(f"resume changed sample bytes: {selection.sample_id}")
        reproduced = generate_sample(
            selection,
            hdf5_path=staged[selection.source_path],
            output_root=reproduction_root,
            commit=args.expected_commit,
            ffmpeg=ffmpeg,
        )
        reproduced_files = file_inventory(reproduced)
        if reproduced_files != before_resume:
            raise ValueError(f"reproduction is not byte-identical: {selection.sample_id}")

        metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=selection.sample_id,
            expected_commit=args.expected_commit,
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        fingerprints.add(fingerprint)
        prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
        if prompt != selection.instruction + "\n":
            raise ValueError("Prompt differs from frozen publisher instruction")
        prompts.add(prompt)
        suite_counts[selection.suite] += 1

        root, context = open_source(selection, staged[selection.source_path])
        try:
            source_rgb = root["data"][selection.demo]["obs"][CAMERA_DATASET]
            role_results: dict[str, Any] = {}
            ranges = {
                "input": (0, INPUT_FRAMES),
                "target": (INPUT_FRAMES, context.total_frames),
            }
            for role, (start, end) in ranges.items():
                decoded = decode_video(sample_dir / f"{role}_video.mp4", ffmpeg=ffmpeg)
                source = np.flip(
                    np.asarray(source_rgb[start:end], dtype=np.uint8), axis=1
                )
                if decoded.shape[0] != end - start:
                    raise ValueError(f"decoded {role} frame count mismatch")
                psnr = decoded_psnr(source, decoded)
                if psnr < 35.0:
                    raise ValueError(f"decoded {role} source PSNR below 35 dB")
                hashes = frame_hashes(decoded)
                if len(set(hashes)) < 2:
                    raise ValueError(f"decoded {role} is frozen")
                minimum_psnr = min(minimum_psnr, psnr)
                role_results[role] = {
                    "source_frame_range": [start, end],
                    "source_to_output_transform": SOURCE_TO_OUTPUT_TRANSFORM,
                    "decoded_frames": len(hashes),
                    "unique_decoded_frames": len(set(hashes)),
                    "source_psnr_db": psnr,
                }
        finally:
            root.close()
        results.append(
            {
                "sample_id": selection.sample_id,
                "candidate_ordinal": selection.candidate_ordinal,
                "suite": selection.suite,
                "strata": list(selection.strata),
                "selection_reason": selection.selection_reason,
                "prompt": selection.instruction,
                "source_uri": selection.source_uri,
                "sample_fingerprint": fingerprint,
                "media": role_results,
                "files": before_resume,
            }
        )

    if len(prompts) != len(selections):
        raise ValueError("Gate B prompts must be unique")
    payload_bytes = sum(
        record["bytes"] for sample in results for record in sample["files"].values()
    )
    report = {
        "schema_version": "task454-independent-output-audit/1",
        "scope": "gate-b-validation",
        "generation_commit": args.expected_commit,
        "raw_manifest_version_id": RAW_MANIFEST_VERSION_ID,
        "raw_manifest_digest_sha256": manifest["manifest_digest_sha256"],
        "source_to_output_transform": SOURCE_TO_OUTPUT_TRANSFORM,
        "selection_sha256": sha256_file(selection_path),
        "sample_count": len(results),
        "payload_object_count": len(results) * 4,
        "payload_bytes": payload_bytes,
        "suite_counts": dict(sorted(suite_counts.items())),
        "unique_fingerprint_count": len(fingerprints),
        "unique_prompt_count": len(prompts),
        "minimum_source_psnr_db": minimum_psnr,
        "resume_verified": True,
        "no_overwrite_verified": True,
        "reproduction_equivalence": "byte-identical",
        "samples": results,
        "status": "PASS",
    }
    payload = (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    write_new_or_exact(args.audit_output.resolve(), payload)
    shutil.rmtree(reproduction_root)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "samples"},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
