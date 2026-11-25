#!/usr/bin/env python3
"""Standard Task 352 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import generate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--num-samples", required=True, type=int)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-root", type=Path)
    source.add_argument("--cache-root", type=Path)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument(
        "--pipeline-commit",
        help="Test-only explicit 40-character commit; formal runs omit this and require a clean worktree.",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    summary = generate_dataset(
        manifest=args.manifest.resolve(),
        output_root=args.output_root.resolve(),
        num_samples=args.num_samples,
        source_root=args.source_root.resolve() if args.source_root else None,
        cache_root=args.cache_root.resolve() if args.cache_root else None,
        formal=args.formal,
        pipeline_commit=args.pipeline_commit,
    )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
