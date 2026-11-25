#!/usr/bin/env python3
"""Independently validate a root of Task 370 samples."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import PipelineError, validate_sample  # noqa: E402


def audit(root: Path, expected_commit: str, ffprobe: str) -> dict[str, object]:
    if not root.is_dir():
        raise PipelineError(f"sample root does not exist: {root}")
    directories = sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    if not directories:
        raise PipelineError("sample root contains no sample directories")
    passed: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    indexes: set[int] = set()
    fingerprints: set[str] = set()
    for directory in directories:
        try:
            result = validate_sample(directory, expected_commit=expected_commit, ffprobe=ffprobe)
            index = int(result["candidate_index"])
            fingerprint = str(result["fingerprint"])
            if index in indexes or fingerprint in fingerprints:
                raise PipelineError("duplicate candidate index or sample fingerprint")
            indexes.add(index)
            fingerprints.add(fingerprint)
            passed.append(result)
        except (OSError, ValueError, PipelineError) as exc:
            failures.append({"sample_id": directory.name, "reason": str(exc)})
    return {
        "schema_version": "task-370-independent-audit/1",
        "sample_root": str(root.resolve()),
        "sample_directories": len(directories),
        "passed": len(passed),
        "failed": len(failures),
        "passed_by_split": dict(sorted(Counter(str(item["split"]) for item in passed).items())),
        "passed_by_scale_kind": dict(sorted(Counter(str(item["scale_kind"]) for item in passed).items())),
        "candidate_indices": sorted(indexes),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Task 370 samples.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.dataset_root, args.expected_commit, args.ffprobe)
        if args.report:
            if args.report.exists():
                raise FileExistsError(f"refusing to overwrite {args.report}")
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    except (OSError, ValueError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
