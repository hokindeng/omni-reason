#!/usr/bin/env python3
"""Standard Task 194 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT, resolve_clean_commit  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import generate_candidate, select_candidates  # noqa: E402
from src.pipeline.source import load_candidate_inventory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--s3-bucket")
    parser.add_argument("--s3-prefix")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise SystemExit("--expected-commit must be a full lowercase 40-character SHA")
    if args.formal:
        observed = resolve_clean_commit(REPOSITORY_ROOT)
        if observed != args.expected_commit:
            raise SystemExit(
                f"clean repository commit {observed} does not equal --expected-commit "
                f"{args.expected_commit}"
            )
    inventory, candidates = load_candidate_inventory(
        args.source_inventory,
        profile=args.profile,
        region=args.region,
    )
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        selected_indexes=args.sample_index,
    )
    results = []
    failures = []
    for ordinal, candidate in enumerate(selected, 1):
        try:
            result = generate_candidate(
                candidate,
                output_root=args.output_root,
                commit=args.expected_commit,
                profile=args.profile,
                region=args.region,
                config=DEFAULT_CONFIG,
                s3_bucket=args.s3_bucket,
                s3_prefix=args.s3_prefix,
            )
            results.append(result)
            print(
                json.dumps(
                    {
                        "event": "sample",
                        "ordinal": ordinal,
                        "total": len(selected),
                        **result,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
        except Exception as exc:
            failure = {
                "sample_id": candidate.sample_id,
                "candidate_index": candidate.index,
                "sequence_id": candidate.sequence_id,
                "window_start": candidate.window_start,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failures.append(failure)
            print(
                json.dumps(
                    {"event": "failure", **failure}, ensure_ascii=False, sort_keys=True
                ),
                flush=True,
            )
    audit = {
        "schema_version": "task194-generation-audit/1",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "pipeline_commit": args.expected_commit,
        "candidate_inventory_digest": inventory["inventory_digest"],
        "candidate_inventory_count": len(candidates),
        "requested_count": len(selected),
        "completed_count": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "event": "complete",
                "completed": len(results),
                "failures": len(failures),
                "audit_output": str(args.audit_output),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
