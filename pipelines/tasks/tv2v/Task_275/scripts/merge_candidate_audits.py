#!/usr/bin/env python3
"""Merge complete, disjoint Task 275 candidate-audit shards."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    shards = [json.loads(path.read_text(encoding="utf-8")) for path in args.input]
    if any(item.get("schema") != "task275-candidate-audit/1" for item in shards):
        raise ValueError("candidate audit shard schema drifted")
    versions = {item.get("pipeline_version") for item in shards}
    candidate_counts = {item.get("candidate_count") for item in shards}
    if len(versions) != 1 or candidate_counts != {627}:
        raise ValueError("candidate audit shards disagree on pipeline/source identity")

    eligible = sorted(
        (value for shard in shards for value in shard["eligible"]),
        key=lambda value: value["ordinal"],
    )
    excluded = sorted(
        (value for shard in shards for value in shard["excluded"]),
        key=lambda value: value["ordinal"],
    )
    combined = sorted((*eligible, *excluded), key=lambda value: value["ordinal"])
    ordinals = [item["ordinal"] for item in combined]
    if ordinals != list(range(1, 628)):
        raise ValueError("candidate audit shards are incomplete or overlapping")

    exclusion_counts = Counter(item["reason"] for item in excluded)
    report = {
        "schema": "task275-candidate-audit/1",
        "pipeline_version": versions.pop(),
        "candidate_count": 627,
        "audited_count": 627,
        "first_audited_ordinal": 1,
        "last_audited_ordinal": 627,
        "eligible_count": len(eligible),
        "excluded_count": len(excluded),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "eligible": eligible,
        "excluded": excluded,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "candidate_count": report["candidate_count"],
                "eligible_count": report["eligible_count"],
                "excluded_count": report["excluded_count"],
                "exclusion_counts": report["exclusion_counts"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
