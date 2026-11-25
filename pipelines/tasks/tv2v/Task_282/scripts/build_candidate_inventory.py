#!/usr/bin/env python3
"""Build Task 282's complete official deterministic candidate inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.annotations import (
    build_candidate_inventory,
    write_json,
    write_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rejections-output", type=Path, required=True)
    args = parser.parse_args()

    inventory, rejections = build_candidate_inventory(args.annotations_root.resolve())
    write_json(args.output.resolve(), inventory)
    rejection_count = write_jsonl(args.rejections_output.resolve(), rejections)
    summary = {
        "candidate_inventory": str(args.output.resolve()),
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "formal_candidate_count": inventory["selection"]["formal_candidate_count"],
        "formal_action_clip_count": inventory["selection"]["formal_action_clip_count"],
        "rejection_count": rejection_count,
        "eligible_rows_by_split": inventory["selection"]["eligible_rows_by_split"],
        "valid": True,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
