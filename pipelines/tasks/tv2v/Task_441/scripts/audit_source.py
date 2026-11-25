#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.inventory import inventory, inventory_digest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the pinned BurstFlicker-S source")
    parser.add_argument("source_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = inventory(args.source_root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result.document, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        "PASS "
        f"sources={result.document['source_count']} "
        f"eligible={result.document['eligible_source_count']} "
        f"excluded={result.document['excluded_count']} "
        f"candidates={result.document['candidate_count']} "
        f"sha256={inventory_digest(result.document)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
