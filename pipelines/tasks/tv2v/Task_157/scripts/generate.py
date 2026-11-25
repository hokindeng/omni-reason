#!/usr/bin/env python3
"""Standard Task 157 generation entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline import Task157Pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-ids", nargs="+")
    parser.add_argument(
        "--source-inventory", type=Path, default=ROOT / ".cache" / "source_inventory.json"
    )
    parser.add_argument(
        "--candidate-manifest", type=Path, default=ROOT / ".cache" / "candidate_manifest.json"
    )
    parser.add_argument("--raw-cache", type=Path, default=ROOT / ".cache" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--download-raw", action="store_true")
    parser.add_argument("--aws-profile")
    parser.add_argument("--s3-output-prefix")
    args = parser.parse_args()
    commit = resolve_clean_commit(ROOT.parents[2])
    pipeline = Task157Pipeline(
        args.source_inventory,
        args.candidate_manifest,
        args.raw_cache,
        args.output,
        commit=commit,
        download_raw=args.download_raw,
        aws_profile=args.aws_profile,
        s3_output_prefix=args.s3_output_prefix,
        require_versioned_sources=True,
    )
    result = pipeline.run(args.num_samples, args.candidate_ids)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
