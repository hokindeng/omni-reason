#!/usr/bin/env python3
"""Independently audit Task 234 sample directories against Raw and Metadata 1.2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT  # noqa: E402
from src.pipeline.pipeline import validate_sample_dir  # noqa: E402
from src.pipeline.source import load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete-source", action="store_true")
    parser.add_argument("--skip-decoded-frame-check", action="store_true")
    args = parser.parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise SystemExit("--expected-commit must be a full lowercase commit SHA")
    inventory, candidates = load_candidates(
        args.raw_root,
        require_complete_source=args.require_complete_source,
        require_videos=False,
    )
    by_sample_id = {candidate.sample_id: candidate for candidate in candidates}
    sample_dirs = sorted(
        item
        for item in args.sample_root.iterdir()
        if item.is_dir() and not item.name.startswith(".")
    )
    results = []
    failures = []
    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    for sample_dir in sample_dirs:
        candidate = by_sample_id.get(sample_dir.name)
        if candidate is None:
            failures.append(
                {"sample_id": sample_dir.name, "error": "unknown deterministic sample ID"}
            )
            continue
        try:
            result = validate_sample_dir(
                sample_dir,
                candidate=candidate,
                expected_commit=args.expected_commit,
                verify_decoded_frames=not args.skip_decoded_frame_check,
            )
            fingerprint = str(result["sample_fingerprint"])
            if fingerprint in fingerprints:
                raise ValueError("duplicate sample fingerprint")
            if candidate.video_id in source_ids:
                raise ValueError("duplicate source video ID")
            fingerprints.add(fingerprint)
            source_ids.add(candidate.video_id)
            results.append(result)
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_dir.name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    audit = {
        "schema_version": "task234-sample-audit/1",
        "pipeline_commit": args.expected_commit,
        "source_inventory_sha256": inventory["candidate_inventory_sha256"],
        "sample_count": len(sample_dirs),
        "valid_count": len(results),
        "failure_count": len(failures),
        "unique_fingerprint_count": len(fingerprints),
        "unique_source_count": len(source_ids),
        "decoded_frame_check": not args.skip_decoded_frame_check,
        "results": results,
        "failures": failures,
        "status": "PASS" if not failures and results else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
