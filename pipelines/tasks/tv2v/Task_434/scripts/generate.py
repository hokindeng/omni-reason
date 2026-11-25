#!/usr/bin/env python3
"""Task 434 Gate A dry-run and Gate B four-file generation entry point."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import PROMPT, TASK_ID, TASK_NAME  # noqa: E402
from core import resolve_clean_commit  # noqa: E402
from src.pipeline.generation import (  # noqa: E402
    GenerationError,
    generate_from_manifest_publication,
)
from src.pipeline.source import catalog_candidates  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    runtime_root = Path(os.environ.get("TASK434_RUNTIME_ROOT", "/opt/task434"))
    def location(name: str, relative: str) -> Path:
        return Path(os.environ.get(name, str(runtime_root / relative)))
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--manifest", type=Path, default=location("TASK434_MANIFEST", "durable/task434.jsonl"))
    parser.add_argument("--audit-output", type=Path, default=location("TASK434_AUDIT_OUTPUT", "durable/task434.audit.json"))
    parser.add_argument("--dataset-root", type=Path, default=location("TASK434_DATASET_ROOT", "raw/data"))
    parser.add_argument("--raw-inventory", type=Path, default=location("TASK434_RAW_INVENTORY", "durable/task434.raw-inventory.json"))
    parser.add_argument("--output-root", "--output", type=Path, default=location("TASK434_OUTPUT_ROOT", "generated/cases"))
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="bounded concurrent samples; default 1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-unfrozen-catalog", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    if args.num_samples is not None and args.num_samples < 0:
        raise SystemExit("--num-samples must be non-negative")
    if args.dry_run:
        if args.selection is not None or args.selection_sha256 is not None or args.full:
            raise SystemExit(
                "--selection, --selection-sha256, and --full are not dry-run options"
            )
        if args.catalog is None:
            raise SystemExit("--catalog is required for --dry-run")
        if args.allow_unfrozen_catalog:
            rows, audit = catalog_candidates(args.catalog, expected_sha256=None)
        else:
            rows, audit = catalog_candidates(args.catalog)
        selected = rows if args.num_samples is None else rows[: args.num_samples]
        print(
            json.dumps(
                {
                    "task": {"id": TASK_ID, "name": TASK_NAME},
                    "prompt": PROMPT,
                    "dry_run": True,
                    "audit": audit,
                    "selected_count": len(selected),
                    "selected_sample_ids": [row["sample_id"] for row in selected],
                    "selected_candidate_keys": [
                        f"{row['event_id']}:{row['spatial_id']}" for row in selected
                    ],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.allow_unfrozen_catalog:
        raise SystemExit("--allow-unfrozen-catalog is test-only and requires --dry-run")
    if args.selection is not None and (args.full or args.num_samples is not None):
        raise SystemExit("--selection cannot be combined with --full or --num-samples")
    if args.full and args.num_samples is not None:
        raise SystemExit("--full cannot be combined with --num-samples")
    if args.selection is not None and args.selection_sha256 is None:
        raise SystemExit("--selection requires --selection-sha256")
    if args.selection is None and args.selection_sha256 is not None:
        raise SystemExit("--selection-sha256 requires --selection")

    missing = [
        name
        for name, value in (
            ("--manifest", args.manifest),
            ("--audit-output", args.audit_output),
            ("--dataset-root", args.dataset_root),
            ("--raw-inventory", args.raw_inventory),
            ("--output-root", args.output_root),
        )
        if value is None
    ]
    if missing:
        raise SystemExit(f"non-dry generation requires: {', '.join(missing)}")

    try:
        head = resolve_clean_commit(ROOT)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    try:
        result = generate_from_manifest_publication(
            args.manifest,
            args.audit_output,
            args.dataset_root,
            args.output_root,
            args.raw_inventory,
            commit=head,
            workers=args.workers,
            num_samples=args.num_samples,
            selection_path=args.selection,
            expected_selection_sha256=args.selection_sha256,
            full_generation=args.selection is None and args.num_samples is None,
            require_frozen_catalog=True,
        )
    except GenerationError as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
