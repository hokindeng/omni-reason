#!/usr/bin/env python3
"""Audit canonical Task_327 samples against their native Raw source frames."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_BIN = PIPELINE_ROOT / "scripts" / "bin"
os.environ["PATH"] = os.pathsep.join(
    (str(Path(sys.executable).parent), str(RUNTIME_BIN), os.environ.get("PATH", ""))
)
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.audit import audit_sample  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--source-root")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        parser.error("--expected-commit must be a full lowercase commit SHA")
    sample_dirs = sorted(
        path
        for path in args.sample_root.iterdir()
        if path.is_dir() and path.name.startswith("Task_327_")
    )
    if not sample_dirs:
        raise ValueError("sample root contains no Task_327 sample directories")
    records = [
        audit_sample(
            path,
            expected_commit=args.expected_commit,
            source_root=args.source_root,
        )
        for path in sample_dirs
    ]
    payload = {
        "schema": "task327-decoded-media-audit/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "status": "PASS",
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: audited {len(records)} sample(s)")


if __name__ == "__main__":
    main()
