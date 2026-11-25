#!/usr/bin/env python3
"""Build Task 245's deterministic trajectory plan and 10,368-candidate manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    CANDIDATE_MANIFEST_SHA256,
    EXPECTED_CANDIDATES,
    QUERY_PLAN_SHA256,
)
from src.pipeline.manifest import build_candidates, build_query_plan, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--query-plan",
        type=Path,
        default=ROOT / "source_manifests" / "the_well_trajectory_plan.jsonl",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "source_manifests" / "candidates.jsonl",
    )
    args = parser.parse_args()
    queries = build_query_plan()
    candidates = build_candidates(queries)
    query_result = write_jsonl(args.query_plan, queries)
    candidate_result = write_jsonl(args.candidates, candidates)
    if query_result["sha256"] != QUERY_PLAN_SHA256:
        raise ValueError("query-plan digest differs from the frozen configuration")
    if candidate_result["sha256"] != CANDIDATE_MANIFEST_SHA256:
        raise ValueError("candidate digest differs from the frozen configuration")
    result = {
        "schema_version": "task245-manifest-build/1",
        "query_plan": query_result,
        "candidates": candidate_result,
        "expected_candidates": EXPECTED_CANDIDATES,
        "space_time_overlap_count": 0,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
