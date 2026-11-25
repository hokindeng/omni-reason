#!/usr/bin/env python3
"""Read-only decoded audit of existing Task 244 four-file samples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.audit import audit_candidate_output
from src.pipeline.source import inspect_source

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _write_create_only(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different audit: {path}")
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    if FULL_COMMIT.fullmatch(args.expected_commit) is None:
        parser.error("--expected-commit must be a full lowercase commit SHA")
    if args.expected_samples is not None and args.expected_samples < 1:
        parser.error("--expected-samples must be positive")

    candidates = inspect_source(args.raw_root.resolve())
    by_sample_id = {candidate.sample_id: candidate for candidate in candidates}
    output_root = args.output_root.resolve()
    if not output_root.is_dir():
        raise ValueError(f"output root does not exist: {output_root}")
    entries = sorted(output_root.iterdir())
    if not entries or any(not entry.is_dir() or entry.name.startswith(".") for entry in entries):
        raise ValueError("output root must contain only non-hidden sample directories")
    if args.expected_samples is not None and len(entries) != args.expected_samples:
        raise ValueError(
            f"expected {args.expected_samples} samples, found {len(entries)}"
        )

    results: list[dict[str, object]] = []
    fingerprints: set[str] = set()
    for entry in entries:
        candidate = by_sample_id.get(entry.name)
        if candidate is None:
            raise ValueError(f"output sample is absent from Raw: {entry.name}")
        overlay = audit_candidate_output(
            candidate,
            entry,
            expected_commit=args.expected_commit,
        )
        metadata = json.loads((entry / "metadata.json").read_text(encoding="utf-8"))
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate sample fingerprint: {fingerprint}")
        fingerprints.add(fingerprint)
        results.append(
            {
                "sample_id": entry.name,
                "candidate_index": candidate.index,
                "split": candidate.split,
                "method": candidate.method,
                "sample_fingerprint": fingerprint,
                "overlay": overlay.to_dict(),
            }
        )
        print(f"PASS {entry.name}", file=sys.stderr, flush=True)

    audit = {
        "schema_version": "task244-output-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "unique_fingerprint_count": len(fingerprints),
        "results": results,
        "valid": True,
    }
    if args.audit_output is not None:
        _write_create_only(args.audit_output.resolve(), audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
