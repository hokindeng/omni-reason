#!/usr/bin/env python3
"""Audit a local Task 15 Validation or Final output tree."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core import validate_metadata_set
from src.pipeline.pipeline import CANONICAL_FILES, validate_sample


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Task 15 output")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    sample_dirs = sorted(path for path in args.output_root.iterdir() if path.is_dir())
    if args.expected_count is not None and len(sample_dirs) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} samples, found {len(sample_dirs)}"
        )
    if args.expected_count == 89:
        expected_ids = {
            f"Task_15_background_replacement_{ordinal:09d}"
            for ordinal in range(90)
            if ordinal != 7
        }
        observed_ids = {path.name for path in sample_dirs}
        if observed_ids != expected_ids:
            raise ValueError(
                "Full output ID set differs from the frozen 89-sample "
                "packaging-eligible population"
            )
    records = []
    for sample_dir in sample_dirs:
        metadata = validate_sample(sample_dir, args.expected_commit)
        records.append(
            {
                "sample_id": sample_dir.name,
                "split": metadata["source"]["split"],
                "source_sequence": metadata["source"]["sample_id"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "files": {
                    name: {
                        "bytes": (sample_dir / name).stat().st_size,
                        "sha256": sha256(sample_dir / name),
                    }
                    for name in CANONICAL_FILES
                },
            }
        )
    metadata_audit = validate_metadata_set(
        [path / "metadata.json" for path in sample_dirs],
        expected_commit=args.expected_commit,
        require_1_2=True,
    )
    fingerprints = [record["sample_fingerprint"] for record in records]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Duplicate logical sample fingerprint")
    report = {
        "schema_version": "task15-output-audit/1",
        "task": "Task_15_background_replacement",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "object_count": len(records) * 4,
        "metadata_audit": metadata_audit,
        "samples": records,
        "status": "PASS",
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
