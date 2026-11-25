#!/usr/bin/env python3
"""Seal the exact merged-code Task 311 Full execution plan without S3 writes."""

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
from src.pipeline.full import build_full_plan, write_json_same_or_fail  # noqa: E402
from src.pipeline.source import NExTQASource  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--source-screening", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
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
    plan = build_full_plan(
        repository_root=REPOSITORY_ROOT,
        commit=commit,
        raw_inventory=raw_inventory,
        screening=screening,
        source=source,
    )
    write_json_same_or_fail(args.output.resolve(), plan)
    print(json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
