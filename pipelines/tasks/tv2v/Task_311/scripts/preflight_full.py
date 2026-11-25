#!/usr/bin/env python3
"""Prove canonical Task 311 Final is empty before the first Full write."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.composite_raw import load_inventory  # noqa: E402
from src.pipeline.full import (  # noqa: E402
    FULL_PREFLIGHT_SCHEMA,
    canonical_digest,
    validate_full_plan,
    write_json_same_or_fail,
)
from src.pipeline.publication import assert_prefix_empty, s3_client  # noqa: E402
from src.pipeline.source import NExTQASource  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--source-screening", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("--expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("Clean checkout differs from --expected-commit")
    raw_inventory = load_inventory(args.raw_inventory.resolve())
    screening = load_source_screening(
        args.source_screening.resolve(),
        raw_inventory=raw_inventory,
    )
    source = NExTQASource(
        args.dataset_root.resolve(),
        require_official_counts=True,
        require_media=False,
        source_screening=screening,
    )
    plan = validate_full_plan(
        json.loads(args.plan.resolve().read_text(encoding="utf-8")),
        repository_root=REPOSITORY_ROOT,
        commit=commit,
        raw_inventory=raw_inventory,
        screening=screening,
        source=source,
    )
    state = assert_prefix_empty(
        s3_client(args.aws_profile, args.region),
        plan["final_prefix"],
    )
    result = {
        "schema": FULL_PREFLIGHT_SCHEMA,
        "status": "PASS_EMPTY",
        "execution_id": plan["execution_id"],
        "pipeline_commit": commit,
        "final_prefix": plan["final_prefix"],
        "version_count": len(state["versions"]),
        "delete_marker_count": len(state["delete_markers"]),
        "multipart_upload_count": len(state["multipart_uploads"]),
        "preflight_sha256": "",
    }
    result["preflight_sha256"] = canonical_digest(result, "preflight_sha256")
    write_json_same_or_fail(args.output.resolve(), result)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
