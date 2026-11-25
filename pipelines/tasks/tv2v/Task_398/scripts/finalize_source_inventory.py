#!/usr/bin/env python3
"""Freeze the eight reviewed Gate B sources from a provisional inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import build_candidates  # noqa: E402
from src.pipeline.source_inventory import finalize_source_inventory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-root", type=Path, required=True)
    parser.add_argument("--provisional-inventory", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite source inventory: {args.output}")
    candidates, candidate_inventory = build_candidates(args.labels_root)
    provisional = json.loads(args.provisional_inventory.read_text(encoding="utf-8"))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    result = finalize_source_inventory(
        provisional,
        selection,
        candidates,
        candidate_inventory["candidate_inventory_sha256"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "source_count": len(result["sources"]),
                "annotation_count": len(result["annotations"]),
                "source_inventory_sha256": result["source_inventory_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
