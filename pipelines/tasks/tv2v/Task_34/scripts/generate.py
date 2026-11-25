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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task_34 motion-transfer TV2V samples")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process only the first N deterministic candidates")
    parser.add_argument("--selection-file", type=Path,
                        help="Frozen representative Gate B candidate selection")
    parser.add_argument("--selection-source-id", action="append",
                        help="Run one or more source IDs from the frozen Gate B selection")
    parser.add_argument("--validation-s3-uri",
                        help="Exact Workflow 3.5 generation-run-bound Gate B prefix; never Final")
    parser.add_argument("--validation-run-id",
                        help="Sealed Workflow 3.5 generation_run_id required with --validation-s3-uri")
    parser.add_argument("--final-s3-uri",
                        help="Canonical Final prefix; accepted only after merged Gate B approval")
    parser.add_argument("--local-only", action="store_true",
                        help="Generate locally without S3 publication")
    args = parser.parse_args()
    if sum(bool(value) for value in (args.local_only, args.validation_s3_uri, args.final_s3_uri)) != 1:
        parser.error(
            "use exactly one of --local-only, --validation-s3-uri, or --final-s3-uri"
        )
    if args.num_samples and args.selection_file:
        parser.error("--num-samples and --selection-file are mutually exclusive")
    if bool(args.validation_s3_uri) != bool(args.validation_run_id):
        parser.error("--validation-s3-uri and --validation-run-id must be supplied together")
    if args.selection_source_id and not args.selection_file:
        parser.error("--selection-source-id requires --selection-file")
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
