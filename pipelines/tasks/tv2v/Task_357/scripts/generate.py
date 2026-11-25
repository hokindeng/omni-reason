#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="root containing all extracted manifest branches",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="root containing every manifest-declared Raw archive",
    )
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--generation-scope", choices=("validation", "full"), required=True
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-raw-sha", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.generation_scope == "full" and (
        args.num_samples is not None or args.ordinals
    ):
        parser.error("Full generation forbids --num-samples and --ordinals")
    if args.shard_count < 1:
        parser.error("--shard-count must be positive")
    if args.shard_index < 0 or args.shard_index >= args.shard_count:
        parser.error("--shard-index must be in [0, shard-count)")
    if args.generation_scope != "full" and (
        args.shard_count != 1 or args.shard_index != 0
    ):
        parser.error("sharding is supported only for Full generation")
    if args.skip_raw_sha and not args.allow_dirty:
        parser.error("--skip-raw-sha requires --allow-dirty")
    if args.allow_dirty:
        if not args.pipeline_commit:
            parser.error("--allow-dirty requires --pipeline-commit")
        commit = args.pipeline_commit
    else:
        if args.pipeline_commit:
            parser.error("formal generation derives its commit from the clean checkout")
        commit = resolve_clean_commit(ROOT)
    ordinals = (
        [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    )
    result = generate(
        extracted_root=args.source_root,
        raw_root=args.raw_root,
        source_manifest_json=args.source_manifest,
        output_root=args.output_dir,
        commit=commit,
        generation_scope=args.generation_scope,
        num_samples=args.num_samples,
        ordinals=ordinals,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
        inventory_json=args.inventory_json,
        verify_raw_sha=not args.skip_raw_sha,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
