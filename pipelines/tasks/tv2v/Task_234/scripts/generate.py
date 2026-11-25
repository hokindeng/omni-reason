#!/usr/bin/env python3
"""Generate deterministic Task 234 four-file samples from extracted SSv2 Raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import generate_candidate, select_candidates  # noqa: E402
from src.pipeline.source import load_candidates  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--expected-commit")
    parser.add_argument("--require-complete-source", action="store_true")
    parser.add_argument("--verify-decoded-frames", action="store_true")
    parser.add_argument(
        "--formal",
        action="store_true",
        help="required for canonical Validation/Full; retained as an explicit run-manifest flag",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.formal:
        raise SystemExit("Task 234 generation requires --formal and a clean worktree")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit and args.expected_commit != commit:
        raise SystemExit(
            f"clean repository commit {commit} does not equal --expected-commit "
            f"{args.expected_commit}"
        )
    inventory, candidates = load_candidates(
        args.raw_root,
        require_complete_source=args.require_complete_source,
        require_videos=False,
        config=DEFAULT_CONFIG,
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
                commit=commit,
                verify_decoded_frames=args.verify_decoded_frames,
                config=DEFAULT_CONFIG,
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
                "split": candidate.split,
                "video_id": candidate.video_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            failures.append(failure)
            print(
                json.dumps(
                    {"event": "failure", **failure},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
    audit = {
        "schema_version": "task234-generation-audit/1",
        "task": {
            "id": DEFAULT_CONFIG.task_id,
            "name": DEFAULT_CONFIG.task_name,
            "modality": "v2v",
        },
        "pipeline_version": DEFAULT_CONFIG.pipeline_version,
        "pipeline_commit": commit,
        "formal": True,
        "verify_decoded_frames": args.verify_decoded_frames,
        "source_inventory": inventory,
        "requested_count": len(selected),
        "completed_count": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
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
