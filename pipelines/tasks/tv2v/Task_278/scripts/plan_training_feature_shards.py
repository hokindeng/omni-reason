#!/usr/bin/env python3
"""Create an exact content-addressed Task 278 training-feature census plan."""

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
    parser.add_argument("--candidate-ledger", type=Path, required=True)
    parser.add_argument("--screening-policy", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--workers-per-shard", type=int, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--publish-s3", action="store_true")
    parser.add_argument("--aws-profile")
    args = parser.parse_args()

    from core import resolve_clean_commit
    from src.pipeline import config
    from src.pipeline.census_shards import publish_file_create_only
    from src.pipeline.sources import create_s3_client, load_source_catalog
    from src.pipeline.training_feature_shards import build_training_feature_plan
    from src.pipeline.training_features import load_screening_policy
    from src.pipeline.training_selection import load_jsonl

    candidate_rows = load_jsonl(
        args.candidate_ledger,
        expected_sha256=config.FULL_CENSUS_CANDIDATE_LEDGER_SHA256,
    )
    policy = load_screening_policy(args.screening_policy)
    client = create_s3_client(args.aws_profile)
    _catalog, source_inventory_sha256 = load_source_catalog(client=client)
    plan = build_training_feature_plan(
        candidate_rows,
        source_inventory_sha256=source_inventory_sha256,
        producing_commit=resolve_clean_commit(REPOSITORY_ROOT),
        screening_policy_id=str(policy["policy_id"]),
        shard_count=args.shard_count,
        workers_per_shard=args.workers_per_shard,
    )
    output = args.output
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(plan, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    printable = plan
    if args.publish_s3:
        if output is None:
            parser.error("--publish-s3 requires --output")
        receipt = publish_file_create_only(
            output,
            f"{plan['s3_uri']}/plan.json",
            client=client,
            content_type="application/json",
        )
        printable = {**plan, "plan_publication": receipt}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
