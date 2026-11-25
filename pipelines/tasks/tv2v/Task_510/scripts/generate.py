#!/usr/bin/env python3
"""Generate Task 510 samples from a frozen JSONL publish manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate, load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-index", type=int, action="append", default=[])
    parser.add_argument("--formal", action="store_true")
    arguments = parser.parse_args()

    if arguments.num_samples is not None and arguments.num_samples < 0:
        raise SystemExit("--num-samples must be non-negative")
    if arguments.sample_index and arguments.num_samples is not None:
        raise SystemExit("use --num-samples or --sample-index, not both")
    if len(set(arguments.sample_index)) != len(arguments.sample_index):
        raise SystemExit("duplicate --sample-index")
    if len(arguments.expected_commit) != 40:
        raise SystemExit("--expected-commit must be a full 40-character SHA")

    commit = resolve_clean_commit(REPOSITORY) if arguments.formal else arguments.expected_commit
    if commit != arguments.expected_commit:
        raise SystemExit("producing commit does not match --expected-commit")
    candidates = load_candidates(arguments.manifest, arguments.source_cache, formal=arguments.formal)
    if any(index < 0 or index >= len(candidates) for index in arguments.sample_index):
        raise SystemExit("--sample-index out of range")
    if arguments.sample_index:
        selected = [candidates[index] for index in arguments.sample_index]
    elif arguments.num_samples is not None:
        selected = candidates[: arguments.num_samples]
    else:
        selected = candidates

    results: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for candidate in selected:
        try:
            results.append(generate(candidate, arguments.output_root, commit))
        except Exception as error:  # noqa: BLE001 - retain every bounded sample failure in the audit
            failures.append(
                {
                    "sample_id": candidate.sample_id,
                    "type": type(error).__name__,
                    "error": str(error),
                }
            )

    manifest_sha256 = hashlib.sha256(arguments.manifest.read_bytes()).hexdigest()
    audit = {
        "schema_version": "task510-generation-audit/1",
        "pipeline_commit": commit,
        "pipeline_mode": "formal-versioned-s3" if arguments.formal else "local-preflight",
        "manifest_sha256": manifest_sha256,
        "candidate_count": len(candidates),
        "requested_count": len(selected),
        "completed_count": len(results),
        "failure_count": len(failures),
        "results": results,
        "failures": failures,
    }
    arguments.audit_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "completed": len(results),
                "failed": len(failures),
                "audit": str(arguments.audit_output),
            },
            sort_keys=True,
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
