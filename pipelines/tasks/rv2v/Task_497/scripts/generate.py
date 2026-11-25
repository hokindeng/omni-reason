#!/usr/bin/env python3
"""Manifest-driven, clean-commit, create-only Task_497 generation."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline import generate_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--raw-receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    args = parser.parse_args()
    if time.time() >= args.deadline:
        raise ValueError("Allocation deadline already expired")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TASK_ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=TASK_ROOT, text=True).strip()
    if actual != args.commit or dirty:
        raise ValueError("Formal generation requires a clean exact commit")
    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    receipts = json.loads(args.raw_receipts.read_text())
    unit_keys = [item.get("unit_key", f"{item['clip']}#segment-{item.get('segment_index', 0):04d}") for item in records]
    if len(set(unit_keys)) != len(records):
        raise ValueError("Duplicate canonical unit in manifest")
    args.outcomes.parent.mkdir(parents=True, exist_ok=True)
    lock = args.outcomes.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    failures = 0
    for record in records:
        if time.time() >= args.deadline:
            raise ValueError("Allocation deadline reached")
        began = datetime.now(timezone.utc).isoformat()
        try:
            receipt = receipts[record["clip"]]
            result = generate_one(record, args.source_root / record["clip"], args.output,
                                  args.commit, receipt["prefix"], receipt["files"])
        except Exception as error:
            result = {
                "clip": record["clip"],
                "unit_key": record.get("unit_key"),
                "segment_index": record.get("segment_index", 0),
                "status": "failed",
                "error": str(error),
            }
            failures += 1
        result.update(started_at=began, finished_at=datetime.now(timezone.utc).isoformat(), commit=args.commit)
        with args.outcomes.open("a") as stream:
            stream.write(json.dumps(result, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps(result), flush=True)
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
