#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic Task 441 V2V samples")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generation-scope", choices=("validation", "full"), required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals", help="comma-separated zero-based candidate ordinals")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.generation_scope == "full" and (args.num_samples is not None or args.ordinals):
        parser.error("Full generation forbids subset selection")
    if args.allow_dirty:
        if not args.pipeline_commit:
            parser.error("--allow-dirty requires --pipeline-commit")
        commit = args.pipeline_commit
    else:
        if args.pipeline_commit:
            parser.error("formal generation derives commit from the clean checkout")
        commit = resolve_clean_commit(REPOSITORY_ROOT)
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate(
        source_root=args.source_root,
        output_root=args.output_dir,
        commit=commit,
        generation_scope=args.generation_scope,
        num_samples=args.num_samples,
        ordinals=ordinals,
        inventory_json=args.inventory_json,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
