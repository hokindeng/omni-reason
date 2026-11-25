#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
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


def sample_index_list(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0:
        raise argparse.ArgumentTypeError("must contain non-negative integers")
    if len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique integers")
    return tuple(sorted(parsed))


def full_commit_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("must be a full 40-character lowercase Git commit SHA")
    return value


def sha256_digest(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task 9 restoration TV2V samples")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-uri")
    parser.add_argument("--profile", help="AWS profile; omit for the default credential chain")
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        help="Process only the first N deterministic candidates, including valid skipped samples",
    )
    parser.add_argument(
        "--sample-indices",
        type=sample_index_list,
        help="Deterministic zero-based indices; cannot combine with --num-samples",
    )
    parser.add_argument(
        "--stage",
        choices=("local", "validation", "final"),
        default="local",
        help="local is safe; validation is Gate B evidence; final requires merged Gate B code",
    )
    parser.add_argument(
        "--pr-number", type=positive_int,
        help="Validation PR number; required for --stage validation",
    )
    parser.add_argument(
        "--head-sha", type=full_commit_sha,
        help="Exact validation PR head SHA; required for --stage validation",
    )
    parser.add_argument(
        "--approved-merge-commit", type=full_commit_sha,
        help="Merged Gate-B commit; required for --stage final",
    )
    parser.add_argument(
        "--generation-run-id",
        type=sha256_digest,
        help="Content-addressed Workflow 3.5 run ID; required for Validation and Final",
    )
    parser.add_argument(
        "--local-only", action="store_true", help="Backward-compatible alias for --stage local"
    )
    parser.add_argument(
        "--range-read",
        action="store_true",
        help="Read selected ZIP members with cached S3 ranges instead of downloading full archives",
    )
    parser.add_argument("--range-cache-root", type=Path)
    parser.add_argument(
        "--source-inventory",
        type=Path,
        help="Local copy of the exact versioned source inventory",
    )
    parser.add_argument(
        "--source-inventory-sha256",
        type=sha256_digest,
        help="Manifest-bound SHA-256 of --source-inventory",
    )
    parser.add_argument(
        "--run-report",
        type=Path,
        help="Write a deterministic summary of rendered, published, reused, and skipped samples",
    )
    args = parser.parse_args()
    if args.local_only:
        if args.stage != "local":
            parser.error("--local-only cannot be combined with a non-local --stage")
        args.stage = "local"
    if args.num_samples is not None and args.sample_indices is not None:
        parser.error("--num-samples and --sample-indices are mutually exclusive")
    if args.stage == "validation" and (args.pr_number is None or args.head_sha is None):
        parser.error("--stage validation requires --pr-number and --head-sha")
    if args.stage != "validation" and (args.pr_number is not None or args.head_sha is not None):
        parser.error("--pr-number and --head-sha are only valid with --stage validation")
    if args.stage == "final" and args.approved_merge_commit is None:
        parser.error("--stage final requires --approved-merge-commit after Gate B merge")
    if args.stage != "final" and args.approved_merge_commit is not None:
        parser.error("--approved-merge-commit is only valid with --stage final")
    if args.stage in {"validation", "final"} and args.generation_run_id is None:
        parser.error("formal Validation and Final require --generation-run-id")
    if args.stage == "local" and args.generation_run_id is not None:
        parser.error("--generation-run-id is valid only for Validation or Final")
    if args.stage in {"validation", "final"} and (
        args.source_inventory is None or args.source_inventory_sha256 is None
    ):
        parser.error(
            "formal Validation and Final require --source-inventory "
            "and --source-inventory-sha256"
        )
    if (args.source_inventory is None) != (args.source_inventory_sha256 is None):
        parser.error(
            "--source-inventory and --source-inventory-sha256 must be provided together"
        )
    config = {
        "raw_root": args.raw_root,
        "output_root": args.output_root,
        "raw_s3_uri": args.raw_uri,
        "profile": args.profile,
        "num_samples": args.num_samples,
        "sample_indices": args.sample_indices,
        "stage": args.stage,
        "pr_number": args.pr_number,
        "head_sha": args.head_sha,
        "approved_merge_commit": args.approved_merge_commit,
        "generation_run_id": args.generation_run_id,
        "range_read": args.range_read,
        "range_cache_root": args.range_cache_root,
        "source_inventory": args.source_inventory,
        "source_inventory_sha256": args.source_inventory_sha256,
    }
    pipeline = TaskPipeline({key: value for key, value in config.items() if value is not None})
    outputs = pipeline.run()
    if args.run_report:
        args.run_report.parent.mkdir(parents=True, exist_ok=True)
        args.run_report.write_text(
            json.dumps(pipeline.last_run_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        digest = hashlib.sha256(args.run_report.read_bytes()).hexdigest()
        print(f"Run report: {args.run_report} sha256={digest}")
    print(f"Generated, validated, and retained {len(outputs)} sample(s) for {args.stage}")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
