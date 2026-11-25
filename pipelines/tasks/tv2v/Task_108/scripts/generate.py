#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import TaskPipeline


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task 108 TV2V samples")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--population-audit",
        type=Path,
        help=(
            "Verified audit JSON used to expand the exact annotation-eligible "
            "population before RVM filtering"
        ),
    )
    parser.add_argument(
        "--renderability-audit",
        type=Path,
        help=(
            "Complete verified RVM audit used to exclude annotation-eligible "
            "candidates that cannot produce every target frame"
        ),
    )
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument(
        "--sample-number",
        action="append",
        type=positive_int,
        dest="sample_numbers",
        help=(
            "Generate one exact audited sample number; repeat for a representative set. "
            "Cannot be combined with --num-samples."
        ),
    )
    parser.add_argument(
        "--publish-uri",
        help="Optional S3 destination; evidence must use the current approved validation stage",
    )
    parser.add_argument(
        "--generation-run-id",
        help=(
            "Workflow 3.5 generation_run_id embedded in a versioned Validation URI "
            "and retained in the Full run manifest"
        ),
    )
    parser.add_argument(
        "--allow-final-after-gate-b",
        action="store_true",
        help="Explicit post-merge authorization flag for canonical Final generation",
    )
    parser.add_argument(
        "--approved-merge-sha",
        help="Required clean merged dev SHA for post-Gate-B Final publishing",
    )
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    values = {key: value for key, value in vars(args).items() if value is not None}
    outputs = TaskPipeline(values).run()
    print(f"Generated and validated {len(outputs)} sample(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
