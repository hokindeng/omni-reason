#!/usr/bin/env python3
"""Build and freeze the complete post-pose-QC Task 380 candidate roster."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.candidates import (  # noqa: E402
    discover_recordings,
    load_raw_inventory,
    qualify_candidates,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.raw_inventory:
        candidates, raw_inventory = load_raw_inventory(args.raw_inventory)
    else:
        candidates, raw_inventory = discover_recordings(args.raw_root)
    _, inventory = qualify_candidates(
        candidates,
        args.raw_root,
        raw_inventory_sha256=raw_inventory["inventory_sha256"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output),
                "pre_qc_candidate_count": inventory["pre_qc_candidate_count"],
                "eligible_candidate_count": inventory["eligible_candidate_count"],
                "pose_qc_exclusion_count": inventory["pose_qc_exclusion_count"],
                "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
