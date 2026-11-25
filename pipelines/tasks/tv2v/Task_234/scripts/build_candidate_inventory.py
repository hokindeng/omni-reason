#!/usr/bin/env python3
"""Build a deterministic annotation/candidate census for Task 234."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete-source", action="store_true")
    parser.add_argument("--require-videos", action="store_true")
    args = parser.parse_args()
    inventory, candidates = load_candidates(
        args.raw_root,
        require_complete_source=args.require_complete_source,
        require_videos=args.require_videos,
    )
    value = {
        **inventory,
        "first_candidate": candidates[0].inventory_record() if candidates else None,
        "last_candidate": candidates[-1].inventory_record() if candidates else None,
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
