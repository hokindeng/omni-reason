#!/usr/bin/env python3
"""Generate, validate, publish, and evict one deterministic Task 249 Full shard."""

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
from src.pipeline.config import FINAL_PREFIX, TASK_ID  # noqa: E402
from src.pipeline.full_shard import (  # noqa: E402
    git_file_sha256,
    materialize_annotations,
    run_full_shard,
    task_tree_sha256,
    validate_execution_plan,
    validate_source_inventory,
)
from src.pipeline.publication import (  # noqa: E402
    parse_s3_uri,
    publish_file_no_overwrite,
    s3_client,
)
from src.pipeline.source import load_candidates  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--ego4d-root", type=Path, required=True)
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--audit-s3-uri")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if args.s3_prefix.rstrip("/") + "/" != FINAL_PREFIX:
        raise ValueError("Full shard destination must be the exact canonical Final prefix")
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("clean checkout differs from --expected-commit")
    if args.audit_output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.audit_output}")
    inventory = validate_source_inventory(
        json.loads(args.source_inventory.read_text(encoding="utf-8"))
    )
    execution_plan = json.loads(args.execution_plan.read_text(encoding="utf-8"))
    if args.apply:
        materialize_annotations(
            inventory=inventory,
            ego4d_root=args.ego4d_root,
            aws_profile=args.aws_profile,
        )
    else:
        annotation_root = args.ego4d_root / "annotations"
        if not annotation_root.is_dir():
            raise ValueError("plan-only requires the two local official annotations")
    candidates, candidate_inventory = load_candidates(args.ego4d_root)
    dependency_lock_sha256 = git_file_sha256(
        REPOSITORY_ROOT,
        commit,
        f"{TASK_ROOT_RELATIVE}/requirements.lock.txt",
    )
    validate_execution_plan(
        execution_plan,
        candidates=candidates,
        candidate_inventory=candidate_inventory,
        commit=commit,
        task_tree_sha256=task_tree_sha256(
            REPOSITORY_ROOT, TASK_ROOT_RELATIVE, commit
        ),
        dependency_lock_sha256=dependency_lock_sha256,
        source_inventory_sha256=inventory["inventory_sha256"],
    )
    if args.shard_index < 0 or args.shard_index >= execution_plan["shard_count"]:
        raise ValueError("--shard-index is outside the sealed execution plan")
    expected_shard_plan = execution_plan["shards"][args.shard_index]
    execution_id = execution_plan["execution_id"]
    shard_count = execution_plan["shard_count"]
    workers = execution_plan["workers_by_shard"][args.shard_index]
    if not args.apply:
        print(
            json.dumps(
                {"status": "PLAN_ONLY", **expected_shard_plan}, sort_keys=True
            )
        )
        return 0

    audit = run_full_shard(
        inventory=inventory,
        ego4d_root=args.ego4d_root,
        frame_cache=args.frame_cache,
        output_root=args.output,
        commit=commit,
        execution_id=execution_id,
        shard_count=shard_count,
        shard_index=args.shard_index,
        workers=workers,
        aws_profile=args.aws_profile,
        expected_shard_plan=expected_shard_plan,
        execution_plan_sha256=execution_plan["plan_sha256"],
    )
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    audit_publication = None
    if args.audit_s3_uri:
        bucket, key = parse_s3_uri(args.audit_s3_uri)
        audit_publication = publish_file_no_overwrite(
            s3_client(args.aws_profile),
            path=args.audit_output,
            bucket=bucket,
            key=key,
            metadata={
                "task-id": TASK_ID,
                "pipeline-commit": commit,
                "execution-id": execution_id,
                "record-kind": "full-shard-audit",
            },
        )
    print(
        json.dumps(
            {
                key: value
                for key, value in {
                    **audit,
                    "sample_audits": None,
                    "objects": None,
                    "audit_publication": audit_publication,
                }.items()
                if value is not None
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
