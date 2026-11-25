#!/usr/bin/env python3
"""Plan or execute the exact create-only Task_498 FineGym Raw ingest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.acquisition import apply_source_plan, build_source_plan, plan_summary  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="perform create-only Raw writes")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest-output", type=Path)
    args = parser.parse_args()
    if args.manifest_output is not None and not args.apply:
        parser.error("--manifest-output requires --apply")
    plan = build_source_plan()
    result = (
        apply_source_plan(
            plan,
            workers=args.workers,
            manifest_output=args.manifest_output.resolve() if args.manifest_output else None,
        )
        if args.apply
        else plan_summary(plan)
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
