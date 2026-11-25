#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate


def resolve_pipeline_commit(requested: str | None, allow_dirty: bool) -> str:
    head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if requested is not None and requested != head and not allow_dirty:
        raise SystemExit(
            "formal Validation/Full generation requires --pipeline-commit "
            "to equal the clean checkout HEAD"
        )
    return requested or head


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 199 dashcam compression-restoration samples."
    )
    parser.add_argument("--raw-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--source-mode",
        choices=("archive-cache", "s3-range"),
        default="archive-cache",
        help="Use full local archives or exact-VersionId S3 ranged ZIP access.",
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--skip-archive-sha", action="store_true")
    parser.add_argument("--allow-partial-inventory", action="store_true")
    args = parser.parse_args()

    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.workers < 1:
        parser.error("--workers must be at least one")
    if (args.skip_archive_sha or args.allow_partial_inventory) and not args.allow_dirty:
        parser.error("development-only Raw relaxations require --allow-dirty")
    status = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain=v1", "--untracked-files=all"],
        text=True,
    )
    if status and not args.allow_dirty:
        raise SystemExit("formal Validation/Full generation requires a clean worktree")
    commit = resolve_pipeline_commit(args.pipeline_commit, args.allow_dirty)
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate(
        raw_cache_dir=args.raw_cache_dir,
        output_root=args.output_dir,
        commit=commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
        inventory_json=args.inventory_json,
        allow_download=not args.no_download,
        verify_archive_sha=not args.skip_archive_sha,
        require_full_inventory=not args.allow_partial_inventory,
        workers=args.workers,
        source_mode=args.source_mode,
    )
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
