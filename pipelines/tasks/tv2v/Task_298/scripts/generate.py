#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import generate  # noqa: E402


def parse_ordinals(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("ordinals must be comma-separated integers") from error
    if not result:
        raise argparse.ArgumentTypeError("at least one ordinal is required")
    return result


def load_ordinals(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        values = [item["ordinal"] for item in payload["samples"]]
    elif isinstance(payload, dict) and isinstance(
        payload.get("retained_record_bindings"), list
    ):
        values = [item["ordinal"] for item in payload["retained_record_bindings"]]
    else:
        raise ValueError(
            "ordinal JSON must be a list, review selection, or retained-record audit"
        )
    result = [int(value) for value in values]
    if not result or len(result) != len(set(result)) or any(value < 0 for value in result):
        raise ValueError("ordinals must be unique nonnegative integers")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a bounded formal Task 298 cohort")
    ordinal_group = parser.add_mutually_exclusive_group(required=True)
    ordinal_group.add_argument("--ordinals", type=parse_ordinals)
    ordinal_group.add_argument("--ordinals-json", type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--annotation-manifest", required=True, type=Path)
    parser.add_argument("--candidate-inventory", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    ordinals = args.ordinals if args.ordinals is not None else load_ordinals(args.ordinals_json)
    report = generate(
        ordinals,
        args.output_root,
        args.cache_root,
        commit,
        args.annotation_manifest,
        candidate_inventory=args.candidate_inventory,
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0 if report["failure_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
