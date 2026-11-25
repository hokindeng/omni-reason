#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT  # noqa: E402
from src.pipeline.pipeline import validate_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Task_598 generated samples")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase commit SHA")
    output_dir = Path(args.output_dir)
    samples = sorted(path for path in output_dir.iterdir() if path.is_dir())
    results = [validate_sample(path, args.expected_commit) for path in samples]
    fingerprints = []
    for path in samples:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        fingerprints.append(metadata["identity"]["sample_fingerprint"])
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample fingerprints detected")
    report = {
        "schema": "task598-sample-audit/1",
        "sample_count": len(samples),
        "payload_object_count": 4 * len(samples),
        "payload_bytes": sum(
            file.stat().st_size for sample in samples for file in sample.iterdir() if file.is_file()
        ),
        "expected_commit": args.expected_commit,
        "sample_ids": [path.name for path in samples],
        "sample_set_sha256": hashlib.sha256("\n".join(path.name for path in samples).encode()).hexdigest(),
        "results": results,
        "valid": True,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
