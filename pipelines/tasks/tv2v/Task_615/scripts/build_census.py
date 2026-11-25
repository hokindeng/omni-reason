#!/usr/bin/env python3
"""Build the frozen Task 615 OpenVid candidate census from local source objects."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.census import (
    CensusError,
    build_census,
    write_json_create_only,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="stream and verify all 85+ GB of source objects; required for formal generation",
    )
    args = parser.parse_args()
    try:
        payload = build_census(
            args.raw_root,
            verify_sha256=args.verify_sha256,
        )
        write_json_create_only(args.output, payload)
    except (CensusError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
