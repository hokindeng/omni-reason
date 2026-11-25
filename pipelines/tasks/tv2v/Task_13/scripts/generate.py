#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import TaskPipeline


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def positive_int_list(value: str) -> list[int]:
    parsed = [positive_int(item.strip()) for item in value.split(",")]
    if not parsed or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique comma-separated positive integers")
    return sorted(parsed)


def full_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("must be a full lowercase 40-character Git SHA")
    return value


def sha256_digest(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("must be a lowercase 64-character SHA-256 digest")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Task 13 sparse-to-full object orbit samples")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-cache", type=Path)
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process exactly the first N deterministic candidates")
    parser.add_argument("--sample-indices", type=positive_int_list,
                        help="Process selected stable candidate ordinals for bounded review")
    parser.add_argument("--stage", choices=("local", "validation", "final"), default="local")
    parser.add_argument("--pr-number", type=positive_int)
    parser.add_argument("--head-sha", type=full_sha)
    parser.add_argument("--approved-merge-commit", type=full_sha)
    parser.add_argument("--generation-run-id", type=sha256_digest)
    parser.add_argument("--blender", default=shutil.which("blender") or "blender")
    parser.add_argument("--abo-metadata", type=Path,
                        help="Local read-only metadata override for deterministic checks")
    parser.add_argument("--gso-key-list", type=Path,
                        help="Local one-name-per-line GSO override for deterministic checks")
    args = parser.parse_args()
    if args.num_samples is not None and args.sample_indices is not None:
        parser.error("--num-samples and --sample-indices are mutually exclusive")
    if args.stage == "validation" and (args.pr_number is None or args.head_sha is None):
        parser.error("--stage validation requires --pr-number and --head-sha")
    if args.stage != "validation" and (args.pr_number is not None or args.head_sha is not None):
        parser.error("--pr-number and --head-sha are only valid for --stage validation")
    if args.stage == "final" and args.approved_merge_commit is None:
        parser.error("--stage final requires --approved-merge-commit")
    if args.stage != "final" and args.approved_merge_commit is not None:
        parser.error("--approved-merge-commit is only valid for --stage final")
    if args.stage in {"validation", "final"} and args.generation_run_id is None:
        parser.error("formal stages require --generation-run-id")
    if args.stage == "local" and args.generation_run_id is not None:
        parser.error("--generation-run-id is only valid for formal stages")
    return args


def main() -> None:
    args = parse_args()
    values = {key: value for key, value in vars(args).items() if value is not None}
    values["root"] = ROOT
    outputs = TaskPipeline(values).run()
    print(f"Generated and validated {len(outputs)} sample(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
