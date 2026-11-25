#!/usr/bin/env python3
"""Generate Task 405 samples from the sealed open-movie source pool."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.film_pipeline import OpenMovieRainRestorationPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.expected_commit) is None:
        parser.error("--expected-commit must be a full lowercase Git SHA")
    if not 1 <= args.num_samples <= 1_000:
        parser.error("--num-samples must be in 1..1000")
    return args


def main() -> None:
    args = parse_args()
    observed_commit = resolve_clean_commit(REPOSITORY_ROOT)
    if observed_commit != args.expected_commit:
        raise SystemExit("--expected-commit differs from the current clean repository HEAD")
    pipeline = OpenMovieRainRestorationPipeline(
        source_root=args.source_root.resolve(),
        source_lock=args.source_lock.resolve(),
        output_root=args.output_root.resolve(),
        producing_commit=args.expected_commit,
    )
    audit = pipeline.generate(pipeline.select(args.num_samples))
    rendered = json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    print(rendered, end="")
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.audit_output.open("x", encoding="utf-8") as output:
                output.write(rendered)
        except FileExistsError as error:
            raise SystemExit(f"refusing to overwrite audit: {args.audit_output}") from error


if __name__ == "__main__":
    main()
