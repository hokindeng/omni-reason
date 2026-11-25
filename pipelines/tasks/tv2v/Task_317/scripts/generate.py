#!/usr/bin/env python3
"""Deterministic first-N generation from a verified OpenUni source inventory."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

TASK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TASK), str(TASK / "src")]
from pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based global candidate offset; Full chunks only")
    parser.add_argument("--workers", type=int, default=1, help="Parallel per-sample workers (1-32)")
    parser.add_argument("--inventory", type=Path, default=Path(os.environ.get("TASK317_INVENTORY", "/opt/task317/source-inventory.json")))
    parser.add_argument("--source-root", type=Path, default=Path(os.environ.get("TASK317_SOURCE_ROOT", "/opt/task317/publisher-pairs")))
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("TASK317_OUTPUT", "/opt/task317/validation")))
    parser.add_argument("--selection", type=Path, default=os.environ.get("TASK317_SELECTION"))
    parser.add_argument("--report", type=Path, default=Path("/opt/task317") / f"generation-audit-{time.time_ns()}.json")
    parser.add_argument("--deadline-epoch", type=float, default=os.environ.get("TASK317_DEADLINE_EPOCH"))
    parser.add_argument("--full-authorized", action="store_true", help="Only after merged Gate B and explicit Full authority")
    args = parser.parse_args()
    if args.deadline_epoch is None:
        parser.error("set TASK317_DEADLINE_EPOCH or --deadline-epoch to an approved absolute deadline")
    result = generate(args, TASK.parents[2])
    print(json.dumps({"sample_count": result["sample_count"], "commit": result["pipeline_commit"], "start_index": result["start_index"], "workers": result["workers"], "statuses": [item["status"] for item in result["samples"]]}))


if __name__ == "__main__":
    main()
