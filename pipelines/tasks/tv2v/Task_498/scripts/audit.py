#!/usr/bin/env python3
"""Audit deterministic local Task_498 samples against exact versioned Raw clips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.media import resolve_ffmpeg  # noqa: E402
from src.pipeline.pipeline import Task498Pipeline  # noqa: E402
from src.pipeline.source import load_raw_manifest  # noqa: E402


def _selectors(value: str) -> list[int]:
    try:
        return [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("selectors must be comma-separated integers") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--selectors", type=_selectors)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--expected-commit")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if args.num_samples is not None and args.selectors is not None:
        parser.error("--num-samples and --selectors are mutually exclusive")
    commit = resolve_clean_commit(args.repository.resolve())
    if args.expected_commit is not None and args.expected_commit != commit:
        parser.error("--expected-commit differs from the clean repository HEAD")
    import boto3

    s3 = boto3.client("s3", region_name="us-east-2")
    pipeline = Task498Pipeline(
        manifest=load_raw_manifest(s3),
        s3=s3,
        output_root=args.output_root.resolve(),
        cache_root=args.cache_root.resolve(),
        commit=commit,
        ffmpeg=resolve_ffmpeg(args.ffmpeg),
        num_samples=args.num_samples,
        selectors=args.selectors,
    )
    result = pipeline.audit()
    encoded = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    if args.audit_output is not None:
        output = args.audit_output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as handle:
            handle.write(encoded)
    print(encoded.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
