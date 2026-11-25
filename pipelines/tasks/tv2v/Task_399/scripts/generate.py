#!/usr/bin/env python3
"""Standard Task_399 generation entry point."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.generator.generator import generate_candidates  # noqa: E402


def _repository_root() -> Path:
    result = subprocess.run(
        ["git", "-C", str(TASK_ROOT), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return Path(result.stdout.strip())


def _parse_indices(value: str) -> list[int]:
    if not value.strip():
        raise argparse.ArgumentTypeError("candidate index list cannot be empty")
    try:
        result = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("candidate indices must be unique")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=False)
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--candidate-indices", type=_parse_indices)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="development-only override; forbidden for sealed Validation and Full",
    )
    args = parser.parse_args()
    if args.num_samples is None and args.candidate_indices is None:
        parser.error("one of --num-samples or --candidate-indices is required")
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    indices = (
        list(range(args.num_samples))
        if args.num_samples is not None
        else list(args.candidate_indices)
    )
    commit = resolve_clean_commit(_repository_root(), allow_dirty=args.allow_dirty)
    report = generate_candidates(indices, output_root=args.output_root, commit=commit)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
