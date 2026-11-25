#!/usr/bin/env python3
"""Generate deterministic Task 325 four-file samples from staged Ditto Raw."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import TASK_NAME  # noqa: E402
from src.pipeline.pipeline import DittoLocalPipeline  # noqa: E402


def indices(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or min(result) < 1 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("indices must be unique positive integers")
    return tuple(sorted(result))


def full_sha(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise argparse.ArgumentTypeError("expected a full lowercase commit SHA")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-indices", type=indices)
    parser.add_argument("--expected-commit", type=full_sha)
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        raise SystemExit("--num-samples must be positive")
    commit = args.expected_commit
    if commit is None:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if args.audit_output and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    pipeline = DittoLocalPipeline(
        metadata_path=args.metadata.resolve(),
        source_root=args.source_root.resolve(),
        output_root=args.output_root.resolve(),
        expected_commit=commit,
    )
    audit = pipeline.generate(pipeline.select(num_samples=args.num_samples, sample_indices=args.sample_indices))
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
