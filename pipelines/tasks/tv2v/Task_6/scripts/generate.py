#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import TaskPipeline


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task_6 autonomous-driving segmentation samples")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-s3-uri")
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process only the first N deterministic candidates")
    parser.add_argument(
        "--sample-index", dest="sample_indices", type=positive_int, action="append", default=[],
        help="Process a reviewed one-based global candidate index without renumbering (repeatable)",
    )
    parser.add_argument(
        "--shard-count", type=positive_int, default=1,
        help="Split formal Full into this many contiguous deterministic shards",
    )
    parser.add_argument(
        "--shard-index", type=nonnegative_int, default=0,
        help="Zero-based contiguous shard to process (requires --shard-count)",
    )
    parser.add_argument("--publish-s3-uri",
                        help="Content-addressed validation/.../runs/<generation-run-id>/gate-b prefix")
    parser.add_argument("--generation-run-id",
                        help="Exact 64-character ID of the sealed generation recipe")
    parser.add_argument(
        "--full-generation-commit",
        help="Exact merged Gate B commit required when publishing canonical Final",
    )
    parser.add_argument("--local-only", action="store_true",
                        help="Deprecated explicit form of the default local-only behavior")
    args = parser.parse_args()
    if args.num_samples is not None and args.sample_indices:
        parser.error("--num-samples and --sample-index are mutually exclusive")
    if args.shard_index >= args.shard_count:
        parser.error("--shard-index must be less than --shard-count")
    if args.shard_count > 1 and (args.num_samples is not None or args.sample_indices):
        parser.error("Full sharding cannot be combined with --num-samples or --sample-index")
    if args.shard_count > 1 and not args.full_generation_commit:
        parser.error("--shard-count greater than 1 requires formal Full publication")
    values = {key: value for key, value in vars(args).items() if value is not None}
    outputs = TaskPipeline(values).run()
    print(f"Generated and validated {len(outputs)} sample(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
