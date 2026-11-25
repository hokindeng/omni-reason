#!/usr/bin/env python3
"""Generate deterministic Task 619 four-file samples."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import GenerationConfig, Task619Pipeline  # noqa: E402


def indices(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or len(result) != len(set(result)) or min(result) < 0:
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(result))


def commit(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise argparse.ArgumentTypeError("must be a full lowercase commit SHA")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke", "validation", "full"), default="smoke")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--candidate-indices", type=indices)
    selection.add_argument("--num-samples", type=int)
    parser.add_argument("--s3-prefix")
    parser.add_argument("--expected-commit", type=commit)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    if args.stage in {"validation", "full"}:
        observed_commit = resolve_clean_commit(REPOSITORY_ROOT)
    else:
        observed_commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    if args.expected_commit and args.expected_commit != observed_commit:
        raise ValueError("--expected-commit differs from repository HEAD")
    if args.audit_output and args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite {args.audit_output}")
    config = GenerationConfig(
        repository_root=REPOSITORY_ROOT,
        source_root=args.source_root.resolve(),
        source_receipt=args.source_receipt.resolve() if args.source_receipt else None,
        output_root=args.output_root.resolve(),
        expected_commit=observed_commit,
        stage=args.stage,
        candidate_indices=args.candidate_indices,
        num_samples=args.num_samples,
        s3_prefix=args.s3_prefix,
    )
    audit = Task619Pipeline(config).generate()
    audit["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        with args.audit_output.open("x", encoding="utf-8") as handle:
            json.dump(audit, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
