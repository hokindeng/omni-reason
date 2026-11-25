#!/usr/bin/env python3
"""Prove two clean-checkout Validation builds are byte-identical."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from core.base import validate_sample_directory  # noqa: E402
from src.pipeline.contract import TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.identity import canonical_digest, write_json_create_only  # noqa: E402


def inventory(root: Path, commit: str) -> list[dict[str, object]]:
    result = []
    samples = sorted(path for path in root.iterdir() if path.is_dir())
    if len(samples) != 8:
        raise ValueError(f"reproduction requires eight samples: {root}")
    for sample in samples:
        validate_sample_directory(sample, expected_commit=commit)
        for path in sorted(item for item in sample.rglob("*") if item.is_file()):
            relative = path.relative_to(root).as_posix()
            result.append(
                {
                    "relative_path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--reproduction", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    primary = inventory(args.primary, args.expected_commit)
    reproduction = inventory(args.reproduction, args.expected_commit)
    if primary != reproduction:
        raise ValueError("fresh-checkout reproduction is not byte-identical")
    report = {
        "schema": "eventkitchen-gate-b-reproduction/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "producing_commit": args.expected_commit,
        "sample_count": 8,
        "object_count": len(primary),
        "total_bytes": sum(int(row["bytes"]) for row in primary),
        "logical_inventory_sha256": canonical_digest(primary),
        "all_objects_byte_identical": True,
        "status": "PASS",
    }
    report["receipt_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(report["receipt_digest"])


if __name__ == "__main__":
    main()
