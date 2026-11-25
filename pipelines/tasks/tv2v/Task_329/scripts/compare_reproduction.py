#!/usr/bin/env python3
"""Require two Task 329 Validation trees to be byte-identical."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def inventory(root: Path) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted((item for item in root.rglob("*") if item.is_file())):
        relative = path.relative_to(root).as_posix()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        result[relative] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first = inventory(args.first)
    second = inventory(args.second)
    if first != second:
        missing = sorted(set(first) - set(second))
        extra = sorted(set(second) - set(first))
        changed = sorted(key for key in set(first) & set(second) if first[key] != second[key])
        raise ValueError(
            f"reproduction differs: missing={missing} extra={extra} changed={changed}"
        )
    report = {
        "schema_version": "task329-reproduction/1",
        "file_count": len(first),
        "bytes": sum(int(item["bytes"]) for item in first.values()),
        "equivalence": "byte-identical",
        "status": "PASS",
        "files": first,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "file_count", "bytes", "equivalence", "status"
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
