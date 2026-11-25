#!/usr/bin/env python3
"""Build a digest-bound immutable Task 278 Full generation plan."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-count", type=positive_int, required=True)
    parser.add_argument("--workers-per-shard", type=positive_int, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--selection-ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    args = parser.parse_args()

    from core import resolve_clean_commit
    from src.pipeline import config
    from src.pipeline.full_shards import build_full_plan, load_episode_audit
    from src.pipeline.sources import create_s3_client, load_source_catalog
    from src.pipeline.training_selection import load_jsonl

    if args.shard_count > config.MAX_FULL_SHARDS:
        parser.error(f"--shard-count must not exceed {config.MAX_FULL_SHARDS}")
    if args.workers_per_shard > config.MAX_GENERATION_WORKERS:
        parser.error(
            f"--workers-per-shard must not exceed {config.MAX_GENERATION_WORKERS}"
        )
    producing_commit = resolve_clean_commit(REPOSITORY_ROOT)
    client = create_s3_client(args.aws_profile)
    catalog, source_inventory_sha256 = load_source_catalog(client=client)
    selection_manifest = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
    selected_candidates = load_jsonl(
        args.selection_ledger,
        expected_sha256=str(selection_manifest["selected_ledger"]["sha256"]),
    )
    plan = build_full_plan(
        catalog,
        load_episode_audit(client=client),
        selection_manifest=selection_manifest,
        selected_candidates=selected_candidates,
        source_inventory_sha256=source_inventory_sha256,
        producing_commit=producing_commit,
        shard_count=args.shard_count,
        workers_per_shard=args.workers_per_shard,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(plan, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    subprocess.run(["git", "diff", "--quiet"], cwd=REPOSITORY_ROOT, check=True)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
