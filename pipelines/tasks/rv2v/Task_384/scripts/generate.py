#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "eval" / "validation-source-pairs.json",
    )
    parser.add_argument("--source-cache", type=Path, default=ROOT / ".cache" / "source")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-indexes")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.sample_indexes:
        parser.error("--num-samples and --sample-indexes are mutually exclusive")
    indexes = (
        [int(value) for value in args.sample_indexes.split(",")]
        if args.sample_indexes
        else None
    )
    result = generate(
        repository_root=REPOSITORY_ROOT,
        source_manifest=args.source_manifest,
        source_cache=args.source_cache,
        output_root=args.output_dir,
        num_samples=args.num_samples,
        sample_indexes=indexes,
        formal=not args.allow_dirty,
        supplied_commit=args.pipeline_commit,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
