#!/usr/bin/env python3
"""Generate the exhaustive Task 279 Full set into resumable local staging."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.multitask_full import (  # noqa: E402
    generate_full_staging,
    load_bound_full_inputs,
)


def require_merged_generation_commit(commit: str) -> None:
    """Require the clean execution commit to be present in trusted origin/dev."""

    reference = "refs/remotes/origin/dev"
    exists = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "show-ref", "--verify", "--quiet", reference],
        check=False,
    )
    if exists.returncode != 0:
        raise ValueError("origin/dev is unavailable; fetch it before Full generation")
    merged = subprocess.run(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "merge-base",
            "--is-ancestor",
            commit,
            reference,
        ],
        check=False,
    )
    if merged.returncode != 0:
        raise ValueError("Full generation commit is not merged into origin/dev")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-plan", type=Path, required=True)
    parser.add_argument("--raw-transfer-plan", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-parent", type=Path, required=True)
    parser.add_argument("--progress-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--merged-generation-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument(
        "--full-generation-approved",
        action="store_true",
        help="required only after Gate B implementation merge",
    )
    args = parser.parse_args()
    if not args.full_generation_approved:
        parser.error("formal Full requires --full-generation-approved")

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.merged_generation_commit != commit:
        raise ValueError("--merged-generation-commit must equal clean repository HEAD")
    require_merged_generation_commit(commit)
    full_plan, raw_inventory = load_bound_full_inputs(
        full_plan_path=args.full_plan.resolve(),
        raw_transfer_plan_path=args.raw_transfer_plan.resolve(),
        raw_inventory_path=args.raw_inventory.resolve(),
    )
    cache_parent = args.cache_parent.resolve()
    cache_parent.mkdir(parents=True, exist_ok=True)
    if cache_parent.is_symlink():
        raise ValueError("cache parent must not be a symlink")

    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=args.aws_profile)
    client = session.client(
        "s3",
        region_name="us-east-2",
        config=Config(
            connect_timeout=15,
            read_timeout=120,
            retries={"max_attempts": 8, "mode": "adaptive"},
        ),
    )
    audit = generate_full_staging(
        client=client,
        full_plan=full_plan,
        raw_inventory=raw_inventory,
        output_root=args.output_root.resolve(),
        cache_parent=cache_parent,
        progress_output=args.progress_output.resolve(),
        audit_output=args.audit_output.resolve(),
        commit=commit,
    )
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "generation_commit": commit,
                "sample_count": audit["sample_count"],
                "payload_object_count": audit["payload_object_count"],
                "payload_bytes": audit["payload_bytes"],
                "generated_count": audit["generated_count"],
                "verified_existing_count": audit["verified_existing_count"],
                "audit_sha256": audit["audit_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
