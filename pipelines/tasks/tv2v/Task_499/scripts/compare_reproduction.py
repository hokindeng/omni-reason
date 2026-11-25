#!/usr/bin/env python3
"""Byte-compare two independently generated Task_499 sample trees."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    args = parser.parse_args()
    left = sorted(p.relative_to(args.left) for p in args.left.rglob("*") if p.is_file())
    right = sorted(p.relative_to(args.right) for p in args.right.rglob("*") if p.is_file())
    if not left:
        raise SystemExit("reproduction trees are empty")
    if left != right:
        raise SystemExit("reproduction file sets differ")
    for relative in left:
        if digest(args.left / relative) != digest(args.right / relative):
            raise SystemExit(f"reproduction differs: {relative}")
    print(f"byte-identical files: {len(left)}")


if __name__ == "__main__":
    main()
