#!/usr/bin/env python3
"""Generate deterministic FaceForensics++ manipulation-region overlays."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit, resolve_development_commit
from src.pipeline.config import (
    EXPECTED_FULL_CANDIDATES,
    PIPELINE_VERSION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import generate_candidate, select_candidates
from src.pipeline.source import inspect_source


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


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
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=non_negative)
    selection.add_argument(
        "--sample-index", type=non_negative, action="append", default=[]
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--validation",
        action="store_true",
        help="Clean-HEAD representative Validation from an inspected Raw subset",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Clean-HEAD Full generation requiring all 4,000 Raw candidates",
    )
    mode.add_argument(
        "--development",
        action="store_true",
        help="Local-only partial-source testing; never publish its output",
    )
    parser.add_argument("--expected-commit")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()

    formal = args.validation or args.full
    scope = "validation" if args.validation else "full" if args.full else "development"
    if formal:
        if not args.expected_commit:
            parser.error("--validation/--full requires --expected-commit")
        if args.audit_output is None:
            parser.error("--validation/--full requires --audit-output")
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.expected_commit != commit:
            raise ValueError("--expected-commit does not equal clean repository HEAD")
    else:
        commit = resolve_development_commit(REPOSITORY_ROOT)
        if args.expected_commit is not None and args.expected_commit != commit:
            raise ValueError("--expected-commit does not equal repository HEAD")

    candidates = inspect_source(
        args.raw_root.resolve(), require_complete=args.full
    )
    if args.full and len(candidates) != EXPECTED_FULL_CANDIDATES:
        raise ValueError(
            f"formal Raw must contain {EXPECTED_FULL_CANDIDATES} candidates"
        )
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_index,
    )
    output_root = args.output_root.resolve()
    results = [
        generate_candidate(candidate, output_root=output_root, commit=commit)
        for candidate in selected
    ]
    fingerprints = [result["sample_fingerprint"] for result in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("selected output contains duplicate sample fingerprints")
    audit = {
        "schema_version": "task244-generation-audit/1",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "pipeline_version": PIPELINE_VERSION,
        "formal": formal,
        "scope": scope,
        "publishable": formal,
        "generation_commit": commit,
        "source_complete": args.full,
        "observed_candidate_count": len(candidates),
        "expected_full_candidate_count": EXPECTED_FULL_CANDIDATES,
        "selection": {
            "mode": (
                "first-n"
                if args.num_samples is not None
                else "explicit-indices"
                if args.sample_index
                else "full-observed-source"
            ),
            "num_samples": args.num_samples,
            "candidate_indices": [candidate.index for candidate in selected],
            "sample_ids": [candidate.sample_id for candidate in selected],
        },
        "states": {
            state: sum(result["state"] == state for result in results)
            for state in ("generated", "verified-existing")
        },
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
    except (
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
