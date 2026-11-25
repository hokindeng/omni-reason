#!/usr/bin/env python3
"""Fail-closed merge of every deterministic Task 249 Full shard audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
TASK_ROOT_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.full_shard import (  # noqa: E402
    git_file_sha256,
    merge_shard_audits,
    task_tree_sha256,
    validate_execution_plan,
    validate_merged_audit,
    validate_source_inventory,
)
from src.pipeline.source import load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--shard-audit", type=Path, action="append", required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("clean checkout differs from --expected-commit")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite merged audit: {args.output}")
    candidates, candidate_inventory = load_candidates(args.ego4d_root)
    source_inventory = validate_source_inventory(
        json.loads(args.source_inventory.read_text(encoding="utf-8"))
    )
    execution_plan = json.loads(args.execution_plan.read_text(encoding="utf-8"))
    validate_execution_plan(
        execution_plan,
        candidates=candidates,
        candidate_inventory=candidate_inventory,
        commit=commit,
        task_tree_sha256=task_tree_sha256(
            REPOSITORY_ROOT, TASK_ROOT_RELATIVE, commit
        ),
        dependency_lock_sha256=git_file_sha256(
            REPOSITORY_ROOT,
            commit,
            f"{TASK_ROOT_RELATIVE}/requirements.lock.txt",
        ),
        source_inventory_sha256=source_inventory["inventory_sha256"],
    )
    audits = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.shard_audit
    ]
    baseline = None
    if args.baseline is not None:
        baseline = validate_merged_audit(
            json.loads(args.baseline.read_text(encoding="utf-8"))
        )
    result = merge_shard_audits(
        audits,
        candidates=candidates,
        execution_plan=execution_plan,
        baseline=baseline,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key not in {"sample_audits", "objects"}
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
