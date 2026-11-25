#!/usr/bin/env python3
"""Prove two generated Task 370 roots byte-identical."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def inventory(root: Path) -> dict[str, str]:
    if not root.is_dir():
        raise ValueError(f"root does not exist: {root}")
    return {
        path.relative_to(root).as_posix(): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two Task 370 output roots.")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        left = inventory(args.left)
        right = inventory(args.right)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    report = {
        "schema_version": "task-370-byte-comparison/1",
        "left": str(args.left.resolve()),
        "right": str(args.right.resolve()),
        "file_count": len(left),
        "identical": left == right,
        "missing_from_left": sorted(set(right) - set(left)),
        "missing_from_right": sorted(set(left) - set(right)),
        "hash_mismatches": sorted(key for key in set(left) & set(right) if left[key] != right[key]),
    }
    if args.report is not None:
        if args.report.exists():
            print(f"ERROR: refusing to overwrite {args.report}", file=sys.stderr)
            return 1
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
