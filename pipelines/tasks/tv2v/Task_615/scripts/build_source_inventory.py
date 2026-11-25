#!/usr/bin/env python3
"""Seal Task 615's exact local or immutable-S3 Raw source inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.source import (
    SourceError,
    build_source_inventory,
    write_json_create_only,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--s3-head-receipt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        receipt = (
            json.loads(args.s3_head_receipt.read_text(encoding="utf-8"))
            if args.s3_head_receipt is not None
            else None
        )
        payload = build_source_inventory(args.raw_root, receipt)
        write_json_create_only(args.output, payload)
    except (OSError, ValueError, SourceError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {key: value for key, value in payload.items() if key != "objects"},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
