#!/usr/bin/env python3
"""Build the deterministic Task 457 candidate inventory from materialized Raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.candidates import build_candidates, inventory_document


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different inventory: {path}")
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates, report = build_candidates(args.raw_root)
    inventory = inventory_document(candidates, report)
    write_new(args.output.resolve(), inventory)
    print(json.dumps({
        "status": "PASS",
        "output": str(args.output.resolve()),
        "candidate_count": len(candidates),
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "report": report,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
