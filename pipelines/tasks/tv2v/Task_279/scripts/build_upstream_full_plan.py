#!/usr/bin/env python3
"""Build the uncapped Task 279 Full plan from both pinned upstream repositories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.upstream_full_plan import derive_upstream_full_plan  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repository", type=Path, required=True)
    parser.add_argument("--annotation-repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = derive_upstream_full_plan(
        source_repository=args.source_repository,
        annotation_repository=args.annotation_repository,
    )
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "source_trajectory_count": plan["source"]["trajectory_count"],
                "source_lfs_declared_bytes": plan["source"]["lfs_declared_bytes"],
                "paired_trajectory_count": plan["pairing"]["paired_trajectory_count"],
                "paired_official_segment_count": plan["paired_official_segment_count"],
                "structural_exclusion_count": plan["structural_exclusion_count"],
                "expected_full_units": plan["expected_full_units"],
                "full_plan_sha256": plan["full_plan_sha256"],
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
