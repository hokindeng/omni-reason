#!/usr/bin/env python3
"""Machine-audit Task_477 media, source binding, resume, and reproduction."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core import validate_metadata_set
from src.pipeline import GoesLightningPipeline, load_selection
from src.pipeline.config import (
    FED_PALETTE,
    FRAMES,
    HEIGHT,
    INVALID_RGB,
    LOGICAL_HEIGHT,
    LOGICAL_WIDTH,
    WIDTH,
)
from src.pipeline.generation import (
    FOUR_FILES,
    build_metadata,
    validate_existing_sample,
)
from src.pipeline.selection import sha256_file, verify_local_raw

LOW_POSITIVE_FED_SUM_PER_FRAME_MAX = 500.0
HIGH_ACTIVITY_FED_SUM_PER_FRAME_MIN = 2_500.0


def decode(path: Path) -> np.ndarray:
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    expected = FRAMES * HEIGHT * WIDTH * 3
    if len(result.stdout) != expected:
        raise ValueError(f"decoded byte count mismatch for {path}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        FRAMES, HEIGHT, WIDTH, 3
    )


def file_inventory(root: Path, sample_ids: list[str]) -> list[dict[str, object]]:
    return [
        {
            "sample_id": sample_id,
            "file": name,
            "bytes": (root / sample_id / name).stat().st_size,
            "sha256": sha256_file(root / sample_id / name),
        }
        for sample_id in sample_ids
        for name in sorted(FOUR_FILES)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection",
        type=Path,
        default=TASK_ROOT / "verification/gate_b_selection.json",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--reproduction-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.output}")
    if args.reproduction_root.exists():
        raise FileExistsError(
            f"refusing to overwrite reproduction root: {args.reproduction_root}"
        )
    selection = load_selection(args.selection)
    raw_audit = verify_local_raw(selection, args.raw_root)
    sample_ids = [item.sample_id for item in selection.samples]
    metadata_audit = validate_metadata_set(
        [args.output_root / sample_id / "metadata.json" for sample_id in sample_ids],
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    pipeline = GoesLightningPipeline(
        selection=selection,
        raw_root=args.raw_root,
        output_root=args.output_root,
        commit=args.expected_commit,
    )
    before = file_inventory(args.output_root, sample_ids)
    resume = pipeline.generate(selection.samples)
    after = file_inventory(args.output_root, sample_ids)
    if before != after or {row["status"] for row in resume["samples"]} != {
        "verified-existing"
    }:
        raise ValueError("zero-write resume verification failed")

    media_checks = []
    for candidate in selection.samples:
        expected_metadata = build_metadata(candidate, selection, args.expected_commit)
        sample_dir = args.output_root / candidate.sample_id
        validate_existing_sample(sample_dir, expected_metadata)
        _metadata, generated = pipeline._generate_one(candidate)
        input_decoded = decode(sample_dir / "input_video.mp4").astype(np.int16)
        target_decoded = decode(sample_dir / "target_video.mp4").astype(np.int16)
        input_error = np.abs(input_decoded - generated["input_frames"].astype(np.int16))
        target_error = np.abs(
            target_decoded - generated["target_frames"].astype(np.int16)
        )
        input_p99 = float(np.percentile(input_error, 99))
        target_p99 = float(np.percentile(target_error, 99))
        if float(input_error.mean()) > 3.0 or input_p99 > 12.0:
            raise ValueError(f"Input decoded/source mismatch for {candidate.sample_id}")
        if float(target_error.mean()) > 3.0 or target_p99 > 15.0:
            raise ValueError(
                f"Target decoded/source mismatch for {candidate.sample_id}"
            )
        palette = np.vstack([FED_PALETTE, INVALID_RGB]).astype(np.int32)
        decoded_classes = np.argmin(
            ((target_decoded.astype(np.int32)[..., None, :] - palette) ** 2).sum(
                axis=-1
            ),
            axis=-1,
        )
        source_classes = np.argmin(
            (
                (generated["target_frames"].astype(np.int32)[..., None, :] - palette)
                ** 2
            ).sum(axis=-1),
            axis=-1,
        )
        source_nonzero = (source_classes > 0) & (source_classes < len(FED_PALETTE))
        decoded_nonzero = (decoded_classes > 0) & (decoded_classes < len(FED_PALETTE))
        nonzero_recall = (
            float(np.mean(decoded_nonzero[source_nonzero]))
            if np.any(source_nonzero)
            else 1.0
        )
        nonzero_precision = (
            float(np.mean(source_nonzero[decoded_nonzero]))
            if np.any(decoded_nonzero)
            else 1.0
        )
        invalid_source = source_classes == len(FED_PALETTE)
        invalid_accuracy = (
            float(np.mean(decoded_classes[invalid_source] == len(FED_PALETTE)))
            if np.any(invalid_source)
            else 1.0
        )
        if (
            nonzero_recall < 0.99
            or nonzero_precision < 0.99
            or invalid_accuracy < 0.999
        ):
            raise ValueError(
                f"Target palette-class preservation failed for {candidate.sample_id}"
            )
        stats = generated["frame_statistics"]
        if not all(
            row["glm"]["nonzero_cells"] < row["abi"]["valid_output_cells"]
            for row in stats
        ):
            raise ValueError(
                f"selected sample lacks zero-FED spatial cells: {candidate.sample_id}"
            )
        media_checks.append(
            {
                "sample_id": candidate.sample_id,
                "input_mean_abs_error": round(float(input_error.mean()), 6),
                "input_p99_abs_error": input_p99,
                "target_mean_abs_error": round(float(target_error.mean()), 6),
                "target_p99_abs_error": target_p99,
                "target_nonzero_recall": round(nonzero_recall, 6),
                "target_nonzero_precision": round(nonzero_precision, 6),
                "target_invalid_mask_accuracy": round(invalid_accuracy, 6),
                "fed_sum": round(sum(row["glm"]["fed_sum"] for row in stats), 4),
                "max_fed": max(row["glm"]["max_fed"] for row in stats),
                "zero_lightning_frames": sum(
                    row["glm"]["fed_sum"] == 0.0 for row in stats
                ),
                "minimum_valid_abi_fraction": min(
                    row["abi"]["valid_output_cells"]
                    / (LOGICAL_HEIGHT * LOGICAL_WIDTH)
                    for row in stats
                ),
                "full_decode": True,
                "source_render_agreement": True,
                "valid_zero_cells_preserved": True,
            }
        )

    clip_sums = [float(row["fed_sum"]) for row in media_checks]
    clip_maxima = [float(row["max_fed"]) for row in media_checks]
    clip_mean_sums_per_frame = [value / FRAMES for value in clip_sums]
    if not any(int(row["zero_lightning_frames"]) > 0 for row in media_checks):
        raise ValueError("target-blind cohort contains no zero-lightning frame")
    if not any(
        value > HIGH_ACTIVITY_FED_SUM_PER_FRAME_MIN
        for value in clip_mean_sums_per_frame
    ):
        raise ValueError("target-blind cohort contains no high-activity clip")
    if not any(
        0.0 < value < LOW_POSITIVE_FED_SUM_PER_FRAME_MAX
        for value in clip_mean_sums_per_frame
    ):
        raise ValueError("target-blind cohort contains no low-activity positive clip")

    reproduction = GoesLightningPipeline(
        selection=selection,
        raw_root=args.raw_root,
        output_root=args.reproduction_root,
        commit=args.expected_commit,
    ).generate(selection.samples)
    reproduced = file_inventory(args.reproduction_root, sample_ids)
    if before != reproduced:
        raise ValueError("fresh reproduction is not byte-identical")
    report = {
        "schema": "task477-gate-b-machine-audit/1",
        "result": "PASS",
        "producing_commit": args.expected_commit,
        "selection_sha256": selection.sha256,
        "raw": raw_audit,
        "metadata": metadata_audit,
        "sample_count": len(sample_ids),
        "payload_object_count": len(before),
        "payload_bytes": sum(int(row["bytes"]) for row in before),
        "resume_verified": True,
        "no_overwrite_verified": True,
        "byte_identical_reproduction_files": len(before),
        "media_checks": media_checks,
        "cohort_activity_coverage": {
            "zero_lightning_frame": True,
            "low_positive_clip": True,
            "high_activity_clip": True,
            "clip_fed_sums": clip_sums,
            "clip_mean_fed_sums_per_frame": clip_mean_sums_per_frame,
            "clip_max_fed": clip_maxima,
            "low_positive_mean_fed_sum_per_frame_max_exclusive": LOW_POSITIVE_FED_SUM_PER_FRAME_MAX,
            "high_activity_mean_fed_sum_per_frame_min_exclusive": HIGH_ACTIVITY_FED_SUM_PER_FRAME_MIN,
        },
        "output_inventory": before,
        "reproduction_statuses": [row["status"] for row in reproduction["samples"]],
        "privacy": "public meteorological remote sensing; no people, accounts, credentials, or PII",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "result",
                    "sample_count",
                    "payload_object_count",
                    "payload_bytes",
                    "resume_verified",
                    "byte_identical_reproduction_files",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
