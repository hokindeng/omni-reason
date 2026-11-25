#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import DatasetArchive, PipelineConfig, TaskPipeline
from src.pipeline.config import RAW_S3_URI
from src.pipeline.validation_store import generate_validation_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic REVIDE Indoor Task 121 samples"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Optional local official REVIDE_inside.zip; otherwise download canonical Raw from S3",
    )
    parser.add_argument("--dataset-uri", default=RAW_S3_URI)
    parser.add_argument(
        "--output-root",
        default=str(PIPELINE_ROOT / "output"),
        help="Local output root or exact-head Task 121 PR 113 Gate B s3:// prefix",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-samples",
        type=int,
        help="Generate/resume the first N candidates in the deterministic frozen order",
    )
    selection.add_argument(
        "--candidate-indices",
        type=int,
        nargs="+",
        help="Generate/resume selected zero-based global candidate indices",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Verify Raw ZIP and print frozen candidate inventory without rendering",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_is_s3 = args.output_root.startswith("s3://")
    if output_is_s3 and args.num_samples is None and args.candidate_indices is None:
        raise SystemExit("Validation S3 output requires an explicit small-batch selection")
    if output_is_s3 and args.num_samples is not None and args.num_samples > 8:
        raise SystemExit("Validation S3 output is limited to at most 8 samples")
    if output_is_s3 and args.candidate_indices is not None and len(args.candidate_indices) > 8:
        raise SystemExit("Validation S3 output is limited to at most 8 samples")
    config = PipelineConfig(
        output_root=Path(args.output_root) if not output_is_s3 else Path("unused-validation-output"),
        num_samples=args.num_samples,
        candidate_indices=tuple(args.candidate_indices) if args.candidate_indices is not None else None,
    )
    pipeline = TaskPipeline(config)
    with DatasetArchive(
        dataset_path=args.dataset_root,
        dataset_uri=args.dataset_uri,
        expected_sha256=config.archive_sha256,
    ) as archive:
        if args.audit_only:
            sequences = pipeline.inventory(archive)
            print(
                f"sequences={len(sequences)} "
                f"frame_pairs={sum(len(sequence.frame_names) for sequence in sequences)}"
            )
            for index, sequence in enumerate(sequences):
                print(
                    f"{index:02d}\t{sequence.stable_key}\t"
                    f"{len(sequence.frame_names)}\t"
                    f"{sequence.frame_names[0]}-{sequence.frame_names[-1]}"
                )
            return
        if output_is_s3:
            outputs = generate_validation_samples(pipeline, archive, args.output_root)
        else:
            outputs = [str(path) for path in pipeline.generate(archive)]
    for output in outputs:
        print(output)
    print(f"validated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()
