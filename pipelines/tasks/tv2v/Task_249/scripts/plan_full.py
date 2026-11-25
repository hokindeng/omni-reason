#!/usr/bin/env python3
"""Plan every deterministic Task 249 Full shard without writing S3."""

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
from src.pipeline.config import FINAL_PREFIX  # noqa: E402
from src.pipeline.full_shard import (  # noqa: E402
    EXECUTION_PLAN_SCHEMA,
    FULL_ENTRYPOINT,
    canonical_digest,
    full_execution_id,
    git_file_sha256,
    shard_plan,
    task_tree_sha256,
    validate_source_inventory,
)
from src.pipeline.source import load_candidates  # noqa: E402


def _workers(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not result or any(item <= 0 or item > 32 for item in result):
        raise argparse.ArgumentTypeError("each worker count must be between 1 and 32")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--workers-by-shard", type=_workers, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("clean checkout differs from --expected-commit")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Full plan: {args.output}")
    inventory = validate_source_inventory(
        json.loads(args.source_inventory.read_text(encoding="utf-8"))
    )
    candidates, candidate_inventory = load_candidates(args.ego4d_root)
    shard_count = len(args.workers_by_shard)
    task_tree_digest = task_tree_sha256(
        REPOSITORY_ROOT, TASK_ROOT_RELATIVE, commit
    )
    dependency_lock_sha256 = git_file_sha256(
        REPOSITORY_ROOT,
        commit,
        f"{TASK_ROOT_RELATIVE}/requirements.lock.txt",
    )
    execution_id = full_execution_id(
        commit=commit,
        task_tree_sha256=task_tree_digest,
        dependency_lock_sha256=dependency_lock_sha256,
        source_inventory_sha256=inventory["inventory_sha256"],
        shard_count=shard_count,
        workers_by_shard=args.workers_by_shard,
    )
    plans = [
        shard_plan(
            candidates,
            commit=commit,
            source_inventory_sha256=inventory["inventory_sha256"],
            execution_id=execution_id,
            shard_count=shard_count,
            shard_index=index,
            workers=workers,
        )
        for index, workers in enumerate(args.workers_by_shard)
    ]
    result = {
        "schema": EXECUTION_PLAN_SCHEMA,
        "status": "PLANNED",
        "pipeline_commit": commit,
        "task_tree_sha256": task_tree_digest,
        "dependency_lock_sha256": dependency_lock_sha256,
        "source_inventory_sha256": inventory["inventory_sha256"],
        "final_prefix": FINAL_PREFIX,
        "entrypoint": FULL_ENTRYPOINT,
        "execution_id": execution_id,
        "candidate_inventory": candidate_inventory,
        "shard_count": shard_count,
        "workers_by_shard": list(args.workers_by_shard),
        "sample_count": sum(item["candidate_count"] for item in plans),
        "clip_count": sum(item["clip_count"] for item in plans),
        "shards": plans,
        "plan_sha256": "",
    }
    result["plan_sha256"] = canonical_digest(result, "plan_sha256")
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
                if key not in {"candidate_inventory", "shards"}
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
