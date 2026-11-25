#!/usr/bin/env python3
"""Require byte-identical independent Task 221 output directories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root: Path) -> dict[str, dict[str, object]]:
    result = {}
    for sample_dir in sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    ):
        names = {path.name for path in sample_dir.iterdir() if path.is_file()}
        if names != FILES:
            raise ValueError(f"four-file contract mismatch: {sample_dir.name}")
        for name in sorted(FILES):
            path = sample_dir / name
            result[f"{sample_dir.name}/{name}"] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    if not result:
        raise ValueError("reproduction inventory is empty")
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
        differing = sorted(
            key for key in set(first) | set(second) if first.get(key) != second.get(key)
        )
        raise ValueError(f"reproduction differs: {differing[:3]}")
    report = {
        "schema_version": "task221-reproduction-audit/1",
        "equivalence": "byte-identical",
        "sample_count": len(first) // 4,
        "payload_object_count": len(first),
        "payload_bytes": sum(int(item["bytes"]) for item in first.values()),
        "matching_payloads": first,
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "equivalence", "sample_count", "payload_object_count", "payload_bytes", "status"
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
