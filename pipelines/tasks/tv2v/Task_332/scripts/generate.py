#!/usr/bin/env python3
"""Generate clean-commit-bound Task 332 Validation or Full samples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        default=PIPELINE_ROOT / "config" / "validation_selection.json",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--first-n", type=int)
    parser.add_argument("--ordinals", help="comma-separated stable global ordinals")
    parser.add_argument("--all-candidates", action="store_true")
    args = parser.parse_args()

    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.pipeline_commit is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
            parser.error("--pipeline-commit must be full lowercase 40-hex")
        if args.pipeline_commit != commit:
            parser.error("--pipeline-commit must equal clean repository HEAD")
    ordinals = None
    if args.ordinals is not None:
        try:
            ordinals = [int(value) for value in args.ordinals.split(",")]
        except ValueError as exc:
            parser.error(f"invalid --ordinals: {exc}")
    result = generate(
        raw_root=args.raw_root,
        candidate_inventory=args.candidate_inventory,
        selection=args.selection,
        output_root=args.output_root,
        commit=commit,
        first_n=args.first_n,
        ordinals=ordinals,
        all_candidates=args.all_candidates,
        work_root=args.work_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
