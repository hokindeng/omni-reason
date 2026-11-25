#!/usr/bin/env python3
"""Generate deterministic Task 246 OpenSurfaces material visualizations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit, resolve_development_commit
from src.pipeline.config import PIPELINE_VERSION, TASK_ID, TASK_NAME
from src.pipeline.pipeline import generate_candidate, select_candidates
from src.pipeline.source import inspect_source


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def write_create_only(path: Path, value: object) -> None:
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
    parser.add_argument("--photo-cache", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument("--sample-index", type=non_negative, action="append", default=[])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--development", action="store_true")
    parser.add_argument("--expected-commit")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    formal = args.validation or args.full
    if formal:
        if not args.expected_commit or args.audit_output is None:
            parser.error("formal generation requires --expected-commit and --audit-output")
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if commit != args.expected_commit:
            raise ValueError("--expected-commit does not equal clean repository HEAD")
    else:
        commit = resolve_development_commit(REPOSITORY_ROOT)
    candidates = inspect_source(args.raw_root.resolve(), args.photo_cache.resolve())
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_index,
    )
    results = [
        generate_candidate(candidate, args.output_root.resolve(), commit)
        for candidate in selected
    ]
    fingerprints = [item["sample_fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("selected output contains duplicate fingerprints")
    audit = {
        "schema_version": "task246-generation-audit/2",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "pipeline_version": PIPELINE_VERSION,
        "scope": "validation" if args.validation else "full" if args.full else "development",
        "generation_commit": commit,
        "candidate_count": len(candidates),
        "selected_indices": [candidate.index for candidate in selected],
        "selected_sample_ids": [candidate.sample_id for candidate in selected],
        "states": {
            state: sum(item["state"] == state for item in results)
            for state in ("generated", "verified-existing")
        },
        "results": results,
        "valid": True,
    }
    if args.audit_output:
        write_create_only(args.audit_output.resolve(), audit)
    print(json.dumps(audit, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None

