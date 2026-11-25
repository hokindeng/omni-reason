#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import BallTrackingPipeline, DatasetArchive, PipelineConfig
from src.pipeline.validation_store import generate_validation_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate approved Task 14 TrackNet ball-tracking samples")
    parser.add_argument("--output-root", help="Local root or exact-head Task 14 PR 89 validation s3:// prefix")
    parser.add_argument("--dataset-root", type=Path, help="Optional extracted TrackNet root for local checks")
    parser.add_argument("--dataset-uri", default="s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_14_ball_tracking/TrackNet/Dataset.zip")
    parser.add_argument("--num-samples", type=int, help="Generate the first N eligible candidates; existing valid IDs are skipped")
    parser.add_argument("--sample-indices", help="Comma-separated one-based eligible indices for stratified Gate B evidence")
    parser.add_argument("--audit-only", action="store_true", help="Read labels and report inventory without rendering")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")
    try:
        sample_indices = {int(value) for value in args.sample_indices.split(",")} if args.sample_indices else None
    except ValueError as exc:
        raise SystemExit("--sample-indices must be comma-separated positive integers") from exc
    if sample_indices and min(sample_indices) < 1:
        raise SystemExit("--sample-indices must be comma-separated positive integers")
    if sample_indices and args.num_samples is not None and len(sample_indices) != args.num_samples:
        raise SystemExit("--num-samples must equal the number of stratified --sample-indices")
    if not args.audit_only and args.output_root is None:
        raise SystemExit("--output-root is required unless --audit-only is used")
    pipeline = BallTrackingPipeline(PipelineConfig())
    with DatasetArchive(args.dataset_root, args.dataset_uri) as archive:
        if args.audit_only:
            candidates, eligible = pipeline.inventory(archive, enforce_expected=args.dataset_root is None)
            exclusions = [candidate for candidate in candidates if candidate.exclusion_reason]
            print(f"pre_exclusion={len(candidates)} eligible={len(eligible)} excluded={len(exclusions)}")
            for candidate in exclusions:
                print(f"excluded {candidate.source_id}: {candidate.exclusion_reason}")
            return
        if args.output_root.startswith("s3://"):
            outputs = generate_validation_samples(
                pipeline, archive, args.output_root, num_samples=args.num_samples, sample_indices=sample_indices
            )
        else:
            outputs = pipeline.generate(
                archive, Path(args.output_root), num_samples=args.num_samples, sample_indices=sample_indices
            )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
