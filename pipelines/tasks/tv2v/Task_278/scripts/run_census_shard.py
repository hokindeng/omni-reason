#!/usr/bin/env python3
"""Run and publish one exact Task 278 full-census shard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-count", type=int, choices=(2, 3), required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--aws-profile")
    args = parser.parse_args()

    from core import resolve_clean_commit
    from src.pipeline.census_shards import build_census_plan, run_census_shard
    from src.pipeline.sources import create_s3_client, load_source_catalog

    producing_commit = resolve_clean_commit(REPOSITORY_ROOT)
    client = create_s3_client(args.aws_profile)
    catalog, source_inventory_sha256 = load_source_catalog(client=client)
    plan = build_census_plan(
        catalog,
        source_inventory_sha256=source_inventory_sha256,
        producing_commit=producing_commit,
        shard_count=args.shard_count,
        workers_per_shard=32,
    )
    if plan["run_id"] != args.expected_run_id:
        raise ValueError(
            f"expected run ID {args.expected_run_id}, computed {plan['run_id']}"
        )
    result = run_census_shard(
        catalog,
        plan=plan,
        shard_index=args.shard_index,
        cache_root=args.cache_root,
        artifact_root=args.output_root,
        client=client,
        aws_profile=args.aws_profile,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
