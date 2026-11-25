#!/usr/bin/env python3
"""Build the complete decoded-media Task 345 candidate inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.inventory import build_inventory, write_inventory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-raw-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = build_inventory(
        args.annotation_root.resolve(), args.raw_root.resolve(),
        args.source_raw_manifest.resolve(),
    )
    write_inventory(args.output.resolve(), inventory)
    summary = {key: inventory[key] for key in (
        "schema_version", "annotation_census", "source_census", "candidate_count",
        "rejection_count", "candidate_inventory_sha256",
    )}
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
