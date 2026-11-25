#!/usr/bin/env python3
"""Prove two Task 614 sample roots byte-identical."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def digest_tree(root: Path) -> dict[str, str]:
    import hashlib

    result: dict[str, str] = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True, type=Path)
    parser.add_argument("--right", required=True, type=Path)
    args = parser.parse_args()
    left = digest_tree(args.left)
    right = digest_tree(args.right)
    if left != right or not left:
        raise SystemExit("sample roots are not nonempty and byte-identical")
    print(json.dumps({"schema": "task-614-reproduction/1", "status": "PASS", "file_count": len(left)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
