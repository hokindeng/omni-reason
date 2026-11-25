#!/usr/bin/env python3
"""Run first N candidates; sparse lists are explicitly labelled audit/review runs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.generator import generate_one, producing_commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=config.COUNT)
    parser.add_argument("--candidate-indices", type=str)
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--report", type=Path)
    parser.add_argument("--development", action="store_true", help="non-formal dirty code smoke only")
    args = parser.parse_args()
    if args.report is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.report = args.output_root / f".audit-{stamp}.json"
    if args.report.exists():
        raise ValueError("report already exists; choose a new run record")
    if not 1 <= args.num_samples <= config.COUNT:
        raise ValueError("num-samples outside 1..10000")
    indices = [int(x) for x in args.candidate_indices.split(",")] if args.candidate_indices else list(range(args.num_samples))
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("empty or duplicate candidate selection")
    for index in indices:
        config.sample_id(index)
    commit = producing_commit(TASK_ROOT.parents[2], not args.development)
    rows = []
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for index in indices:
        try:
            row = generate_one(args.output_root, index, commit)
        except Exception as exc:
            with args.report.open("x") as handle:
                json.dump({"status": "FAIL", "failed_candidate": index, "error": str(exc), "completed": rows}, handle, indent=2)
            raise
        rows.append(row)
        print(json.dumps({"index": index, "disposition": row["disposition"], "status": row["status"]}), flush=True)
    result = {"schema": "task407-generation-audit/1", "status": "PASS", "formal": not args.development,
              "producing_commit": commit, "candidate_indices": indices, "sample_count": len(rows),
              "object_count": 4 * len(rows), "bytes": sum(o["bytes"] for r in rows for o in r["objects"]),
              "difficulty_counts": dict(Counter(r["difficulty"] for r in rows)),
              "negative_count": sum(r["negative"] for r in rows), "samples": rows}
    with args.report.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
