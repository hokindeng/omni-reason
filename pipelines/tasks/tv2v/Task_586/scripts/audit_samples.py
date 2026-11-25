#!/usr/bin/env python3
"""Independently revalidate generated Task 586 sample directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    load_candidates,
    load_source_inventory,
    select_candidates,
    validate_sample_dir,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-index", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates, candidate_sha = load_candidates(args.candidate_inventory)
    selected = select_candidates(
        candidates, num_samples=None, selected_indexes=args.sample_index
    )
    sources, source_sha = load_source_inventory(args.source_inventory)
    results = [
        validate_sample_dir(
            args.output_root / candidate.sample_id,
            candidate=candidate,
            source=sources[(candidate.split, candidate.video_id)],
            expected_commit=args.expected_commit,
            candidate_inventory_sha256=candidate_sha,
            source_inventory_sha256=source_sha,
        )
        for candidate in selected
    ]
    payload = {
        "schema_version": "task586-independent-audit/1",
        "task_id": "Task_586",
        "pipeline_commit": args.expected_commit,
        "sample_count": len(results),
        "samples": results,
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "PASS", "sample_count": len(results)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
