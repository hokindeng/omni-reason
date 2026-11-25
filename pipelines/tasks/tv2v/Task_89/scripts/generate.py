#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task_89 piano-performance-to-score samples")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--window-seconds", type=positive_float, default=30.0)
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process only the first N deterministic candidates")
    parser.add_argument("--selection-file", type=Path,
                        help="Generate only the explicit Gate B candidate selection JSON")
    parser.add_argument("--source-inventory", type=Path,
                        help="Version-pinned Task 89 Raw inventory JSON")
    parser.add_argument("--source-inventory-sha256",
                        help="SHA-256 of --source-inventory")
    parser.add_argument("--validation-s3-uri",
                        help="Generation-run-bound Gate B Validation prefix; never use Final")
    parser.add_argument("--validation-run-id",
                        help="Workflow 3.5 Generation Run Manifest ID bound to Validation")
    parser.add_argument("--final-s3-uri",
                        help="Canonical Final prefix; use only from merged Gate-B-approved code")
    parser.add_argument("--local-only", action="store_true",
                        help="Generate locally without S3 publication")
    args = parser.parse_args()
    if sum(bool(value) for value in (args.local_only, args.validation_s3_uri, args.final_s3_uri)) != 1:
        parser.error(
            "use exactly one of --local-only, --validation-s3-uri, or --final-s3-uri"
        )
    if bool(args.validation_s3_uri) != bool(args.validation_run_id):
        parser.error("--validation-s3-uri and --validation-run-id must be supplied together")
    if args.num_samples and args.selection_file:
        parser.error("--num-samples and --selection-file are mutually exclusive")
    if bool(args.source_inventory) != bool(args.source_inventory_sha256):
        parser.error("--source-inventory and --source-inventory-sha256 must be supplied together")
    from src.pipeline import TaskPipeline
    if args.validation_s3_uri:
        TaskPipeline._validate_validation_uri(args.validation_s3_uri, args.validation_run_id)

    config = {key: value for key, value in vars(args).items() if value is not None}
    outputs = TaskPipeline(config).run()
    print(f"Generated, skipped, or validated {len(outputs)} candidate(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
