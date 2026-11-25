#!/usr/bin/env python3
"""Build and commit a deterministic Task 434 manifest/audit publication."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.source import build_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=(
            "JSONL payload in an existing directory, without '..'; its sibling "
            "<name>.commit.json is the commit point"
        ),
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        required=True,
        help=(
            "offline audit payload in the same existing canonical directory as "
            "--output, without '..'"
        ),
    )
    parser.add_argument(
        "--allow-unfrozen-catalog",
        action="store_true",
        help="test-only: bypass the official CATALOG.csv SHA-256 guard",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.allow_unfrozen_catalog:
        audit = build_manifest(
            args.catalog,
            args.output,
            args.audit_output,
            expected_sha256=None,
        )
    else:
        audit = build_manifest(args.catalog, args.output, args.audit_output)
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
