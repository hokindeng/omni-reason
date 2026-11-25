#!/usr/bin/env python3
"""Build Task279's uncapped, Full-bound canonical Raw transfer plan."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.upstream_full_plan import (  # noqa: E402
    derive_upstream_raw_transfer_plan,
)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Full plan must be a JSON object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repository", type=Path, required=True)
    parser.add_argument("--annotation-repository", type=Path, required=True)
    parser.add_argument("--full-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing existing output: {output}")
    plan = derive_upstream_raw_transfer_plan(
        source_repository=args.source_repository,
        annotation_repository=args.annotation_repository,
        full_plan=_read_json(args.full_plan.resolve()),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "object_count": plan["object_count"],
                "trajectory_count": plan["trajectory_count"],
                "annotation_count": plan["annotation_count"],
                "total_bytes": plan["total_bytes"],
                "raw_transfer_plan_sha256": plan["raw_transfer_plan_sha256"],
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
