#!/usr/bin/env python3
"""Dataset-level structural and Task 17 temporal-contract verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline.config import DATASET_DIRECTORY
from src.pipeline.pipeline import validate_task17_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate canonical Task 17 sample directories.")
    parser.add_argument("--dataset-root", type=Path, required=True, help=f"Directory named {DATASET_DIRECTORY}.")
    parser.add_argument(
        "--expected-commit",
        required=True,
        help="Full producing commit required by Metadata Contract 1.2.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.dataset_root
    if root.name != DATASET_DIRECTORY:
        print(f"dataset root must be named {DATASET_DIRECTORY}, got {root.name}", file=sys.stderr)
        return 2
    samples = sorted(path for path in root.glob(f"{DATASET_DIRECTORY}_*") if path.is_dir())
    failures: list[dict[str, str]] = []
    fingerprints: set[str] = set()
    for sample in samples:
        try:
            validate_task17_sample(sample, expected_pipeline_commit=args.expected_commit)
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            fingerprint = metadata["identity"]["sample_fingerprint"]
            if fingerprint in fingerprints:
                raise ValueError("duplicate logical sample fingerprint")
            fingerprints.add(fingerprint)
        except Exception as exc:
            failures.append({"sample": sample.name, "error": str(exc)})
    report = {"samples_checked": len(samples), "failures": failures, "unique_fingerprints": len(fingerprints)}
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if samples and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
