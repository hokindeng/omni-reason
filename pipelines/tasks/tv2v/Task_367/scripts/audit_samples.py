#!/usr/bin/env python3
"""Verify every canonical Task 367 sample in one output root."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import PipelineError, validate_tracking_sample  # noqa: E402


def verify_dataset(dataset_root: Path, expected_commit: str, ffprobe: str = "ffprobe") -> dict[str, object]:
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise PipelineError(f"dataset root does not exist: {dataset_root}")
    sample_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir() and not path.name.startswith("."))
    if not sample_dirs:
        raise PipelineError("dataset root contains no sample directories")
    passed: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    indexes: set[int] = set()
    fingerprints: set[str] = set()
    for sample_dir in sample_dirs:
        try:
            result = validate_tracking_sample(
                sample_dir, expected_commit=expected_commit, ffprobe=ffprobe
            )
            candidate_index = int(result["candidate_index"])
            fingerprint = str(result["fingerprint"])
            if candidate_index in indexes or fingerprint in fingerprints:
                raise PipelineError("duplicate candidate index or fingerprint")
            indexes.add(candidate_index)
            fingerprints.add(fingerprint)
            passed.append(result)
        except (OSError, ValueError, PipelineError) as exc:
            failures.append({"sample_name": sample_dir.name, "reason": str(exc)})
    return {
        "dataset_root": str(dataset_root.resolve()),
        "sample_directories": len(sample_dirs),
        "passed": len(passed),
        "failed": len(failures),
        "passed_by_split": dict(Counter(str(item["split"]) for item in passed)),
        "candidate_indices": sorted(indexes),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify canonical Task 367 outputs.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = verify_dataset(args.dataset_root, args.expected_commit, args.ffprobe)
    except (OSError, ValueError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.report:
        if args.report.exists():
            print(f"ERROR: refusing to overwrite {args.report}", file=sys.stderr)
            return 1
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
