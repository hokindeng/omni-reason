#!/usr/bin/env python3
"""Generate deterministic Task_454 Gate B or complete Full samples."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import boto3


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import FULL_COMMIT  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    generate_sample,
    load_and_validate_raw_manifest,
    load_selection_document,
    resolve_ffmpeg,
    stage_sources,
    validate_selection_against_manifest,
)


def generate_one(arguments: tuple[Any, Path, Path, str, str]) -> str:
    selection, hdf5_path, output_root, commit, ffmpeg = arguments
    return str(
        generate_sample(
            selection,
            hdf5_path=hdf5_path,
            output_root=output_root,
            commit=commit,
            ffmpeg=ffmpeg,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection",
        type=Path,
        default=PIPELINE_ROOT / "verification/gate_b_selection.json",
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--ordinals",
        help="optional comma-separated engineering-smoke subset; formal Gate B omits this",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        help="optional first-N deterministic pilot; formal Gate B and Full omit this",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ffmpeg")
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")

    scope, selections, exclusions, document = load_selection_document(
        args.selection.resolve()
    )
    if args.ordinals and args.num_samples is not None:
        parser.error("--ordinals and --num-samples are mutually exclusive")
    if args.num_samples is not None:
        if args.num_samples < 0:
            parser.error("--num-samples must be non-negative")
        selections = selections[: args.num_samples]
    if args.ordinals:
        requested = [int(value) for value in args.ordinals.split(",")]
        if len(requested) != len(set(requested)):
            parser.error("--ordinals contains duplicates")
        by_ordinal = {item.candidate_ordinal: item for item in selections}
        if any(value not in by_ordinal for value in requested):
            parser.error("--ordinals contains a value outside Gate B selection")
        selections = [by_ordinal[value] for value in requested]
    s3 = boto3.client("s3", region_name="us-east-2")
    manifest = load_and_validate_raw_manifest(s3)
    validate_selection_against_manifest(selections, manifest)
    staged = stage_sources(selections, cache_root=args.cache_root.resolve(), s3=s3)
    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    output_root = args.output_root.resolve()
    jobs = [
        (
            selection,
            staged[selection.source_path],
            output_root,
            args.expected_commit,
            ffmpeg,
        )
        for selection in selections
    ]
    generated = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for selection, output in zip(selections, executor.map(generate_one, jobs)):
            generated.append(output)
            print(
                json.dumps(
                    {
                        "event": "generated",
                        "sample_id": selection.sample_id,
                        "path": output,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "event": "generation_complete",
                "scope": scope,
                "sample_count": len(generated),
                "eligible_count": document.get("eligible_count", len(selections)),
                "exclusion_count": len(exclusions),
                "expected_commit": args.expected_commit,
                "output_root": str(output_root),
                "workers": args.workers,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
