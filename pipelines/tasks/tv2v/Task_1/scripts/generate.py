#!/usr/bin/env python3
import argparse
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


def full_commit_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("must be a full 40-character lowercase Git commit SHA")
    return value


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


def nonnegative_int_list(value: str) -> list[int]:
    try:
        parsed = [nonnegative_int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated non-negative integers") from error
    if not parsed or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return sorted(parsed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate unified Task_1 medical-segmentation TV2V samples"
    )
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--stride", type=int, default=60)
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process only the first N deterministic samples")
    parser.add_argument("--sample-indices", type=nonnegative_int_list,
                        help="Process selected deterministic sample indices, for example 0,6,41")
    parser.add_argument("--source-registry", type=Path)
    parser.add_argument("--profile-registry", type=Path)
    parser.add_argument(
        "--profile-id",
        default="M-028",
        help="Implemented profile to run locally; publication remains locked until all profiles exist",
    )
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--audit-labels-only", action="store_true",
                        help="Read all Raw labels, verify values 0/1/2, emit a JSON audit, and stop")
    parser.add_argument("--audit-report", type=Path,
                        help="Write --audit-labels-only JSON to this local path")
    parser.add_argument(
        "--stage",
        choices=("local", "validation", "final"),
        default="local",
        help="local is the safe default; validation is Gate B evidence; final requires merged Gate B code",
    )
    parser.add_argument("--pr-number", type=positive_int,
                        help="Validation PR number; required for --stage validation")
    parser.add_argument("--head-sha", type=full_commit_sha,
                        help="Exact validation PR head SHA; required for --stage validation")
    parser.add_argument("--approved-merge-commit", type=full_commit_sha,
                        help="Merged Gate-B commit; required for --stage final")
    parser.add_argument("--local-only", action="store_true",
                        help="Backward-compatible alias for --stage local")
    args = parser.parse_args()
    if args.local_only:
        if args.stage != "local":
            parser.error("--local-only cannot be combined with a non-local --stage")
        args.stage = "local"
    if args.num_samples is not None and args.sample_indices is not None:
        parser.error("--num-samples and --sample-indices are mutually exclusive")
    if args.audit_report is not None and not args.audit_labels_only:
        parser.error("--audit-report requires --audit-labels-only")
    if args.audit_labels_only and args.stage != "local":
        parser.error("--audit-labels-only is Raw read-only and requires --stage local")
    if args.audit_labels_only and (args.num_samples is not None or args.sample_indices is not None):
        parser.error("--audit-labels-only cannot be combined with sample selection")
    if args.stage == "validation" and (args.pr_number is None or args.head_sha is None):
        parser.error("--stage validation requires --pr-number and --head-sha")
    if args.stage != "validation" and (args.pr_number is not None or args.head_sha is not None):
        parser.error("--pr-number and --head-sha are only valid with --stage validation")
    if args.stage == "final" and args.approved_merge_commit is None:
        parser.error("--stage final requires --approved-merge-commit after Gate B merge")
    if args.stage != "final" and args.approved_merge_commit is not None:
        parser.error("--approved-merge-commit is only valid with --stage final")
    config = {key: value for key, value in vars(args).items() if value is not None}
    pipeline = TaskPipeline(config)
    if args.audit_labels_only:
        payload = json.dumps(pipeline.audit_labels(), indent=2, sort_keys=True) + "\n"
        if args.audit_report:
            args.audit_report.parent.mkdir(parents=True, exist_ok=True)
            args.audit_report.write_text(payload, encoding="utf-8")
            print(f"Raw label audit PASS: {args.audit_report}")
        else:
            print(payload, end="")
        return
    outputs = pipeline.run()
    print(f"Generated and validated {len(outputs)} sample(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
