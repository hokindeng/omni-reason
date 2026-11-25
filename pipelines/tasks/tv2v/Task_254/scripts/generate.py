#!/usr/bin/env python3
"""Generate deterministic Task 254 four-file RGB-to-depth-map samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline.catalog import (
    catalog,
    load_inventory,
    select_candidates,
)
from src.pipeline.config import DEFAULT_CONFIG
from src.pipeline.sample_io import generate_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=TASK_ROOT / "config" / "candidate_inventory.json",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=TASK_ROOT / "output")
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices", type=int, nargs="+")
    parser.add_argument("--expected-commit")
    parser.add_argument("--verify-raw", action="store_true")
    parser.add_argument(
        "--formal",
        action="store_true",
        help="require clean exact commit, complete inventory, and versioned Raw identity",
    )
    return parser.parse_args()


def current_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def main() -> int:
    args = parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT) if args.formal else current_commit()
    if args.expected_commit and args.expected_commit != commit:
        raise SystemExit(
            f"generation commit {commit} does not equal --expected-commit {args.expected_commit}"
        )
    inventory = load_inventory(
        args.inventory,
        require_complete=args.formal,
        require_raw_identity=args.formal,
    )
    population = catalog(inventory, raw_root=args.raw_root)
    selected = select_candidates(
        population,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
    )
    results: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for ordinal, candidate in enumerate(selected, 1):
        try:
            result = generate_candidate(
                candidate,
                output_root=args.output_root,
                commit=commit,
                verify_raw=args.verify_raw,
            )
            results.append(result)
            print(
                json.dumps(
                    {"event": "sample", "ordinal": ordinal, "total": len(selected), **result},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 -- batch audit must retain every failure.
            failure = {
                "candidate_index": candidate.candidate_index,
                "sample_id": candidate.sample_id,
                "split": candidate.split,
                "video_id": candidate.video_id,
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            print(json.dumps({"event": "failure", **failure}, sort_keys=True), flush=True)
    audit = {
        "schema": "task254-generation-audit/1",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": DEFAULT_CONFIG.modality,
        },
        "pipeline_version": DEFAULT_CONFIG.pipeline_version,
        "pipeline_commit": commit,
        "formal": args.formal,
        "verify_raw": args.verify_raw,
        "source_inventory_digest": inventory["inventory_digest"],
        "population_count": inventory["candidate_count"],
        "requested_count": len(selected),
        "completed_count": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    audit_output = args.audit_output or args.output_root / "_generation_audit.json"
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "completed": len(results),
                "failures": len(failures),
                "audit_output": str(audit_output),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
