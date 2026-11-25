#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 182 MOSEv2 object-overlay samples."
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument(
        "--source-inventory-json",
        type=Path,
        help="reuse an exact frozen full-source census produced by --audit-only",
    )
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-partial-source", action="store_true")
    args = parser.parse_args()

    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.allow_partial_source and not args.allow_dirty:
        parser.error("--allow-partial-source is development-only and requires --allow-dirty")
    if args.source_inventory_json and args.allow_partial_source:
        parser.error("--source-inventory-json requires the pinned full source")
    if args.source_inventory_json and args.audit_only:
        parser.error("--audit-only must perform a fresh full-source census")

    status = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True,
    )
    if status and not args.allow_dirty:
        raise SystemExit("formal Validation/Full generation requires a clean worktree")
    head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    commit = args.pipeline_commit or head
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        parser.error("--pipeline-commit must be a full lowercase Git SHA")
    if not args.allow_dirty and commit != head:
        raise SystemExit("formal pipeline commit must equal the clean checkout HEAD")

    ordinals = None
    if args.ordinals:
        try:
            ordinals = [int(value) for value in args.ordinals.split(",")]
        except ValueError as error:
            parser.error(f"--ordinals must be comma-separated integers: {error}")

    result = generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        commit=commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
        require_full_source=not args.allow_partial_source,
        inventory_json=args.inventory_json,
        source_inventory_json=args.source_inventory_json,
        audit_only=args.audit_only,
    )
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
