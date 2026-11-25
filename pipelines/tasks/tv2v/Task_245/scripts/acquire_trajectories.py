#!/usr/bin/env python3
"""Select frozen Task 245 trajectories from public, revision-pinned The Well shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import QUERY_PLAN_SHA256
from src.pipeline.manifest import build_query_plan, load_jsonl, sha256_file, write_jsonl
from src.pipeline.the_well import acquire_query


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-plan", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="optional local mirror root; otherwise use public HTTP byte ranges",
    )
    parser.add_argument("--query-ids", help="comma-separated query IDs")
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--timeout-seconds", type=float, default=1000.0)
    args = parser.parse_args()
    if args.max_queries is not None and args.max_queries < 0:
        parser.error("--max-queries must be non-negative")
    if sha256_file(args.query_plan) != QUERY_PLAN_SHA256:
        raise ValueError("query plan does not match the frozen Task 245 scope")
    queries = load_jsonl(args.query_plan)
    if queries != build_query_plan():
        raise ValueError("query plan content does not match the deterministic scope")
    if args.query_ids:
        wanted = args.query_ids.split(",")
        if len(wanted) != len(set(wanted)):
            parser.error("--query-ids contains duplicates")
        by_id = {query["query_id"]: query for query in queries}
        missing = set(wanted) - set(by_id)
        if missing:
            parser.error(f"unknown query IDs: {sorted(missing)}")
        queries = [by_id[query_id] for query_id in wanted]
    if args.max_queries is not None:
        queries = queries[: args.max_queries]
    if args.source_root is not None:
        by_source_path = {query["source_path"]: query for query in queries}
        for source_path, query in by_source_path.items():
            local_path = args.source_root / source_path
            if not local_path.is_file():
                raise ValueError(f"local The Well shard is missing: {local_path}")
            if local_path.stat().st_size != int(query["source_shard_bytes"]):
                raise ValueError(f"local The Well shard byte count mismatch: {local_path}")
            if sha256_file(local_path) != query["source_shard_sha256"]:
                raise ValueError(f"local The Well shard digest mismatch: {local_path}")
    rows = []
    written = 0
    skipped = 0
    for query in queries:
        status, row = acquire_query(
            query,
            args.raw_root,
            source_root=args.source_root,
            verify_local_shard=False,
            timeout_seconds=args.timeout_seconds,
        )
        written += status == "written"
        skipped += status == "skipped"
        rows.append(row)
    inventory = write_jsonl(args.inventory, rows)
    print(
        json.dumps(
            {
                "schema_version": "task245-acquisition/2",
                "trajectories": len(queries),
                "written": written,
                "skipped": skipped,
                "failed": 0,
                "inventory": inventory,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
