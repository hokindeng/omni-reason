#!/usr/bin/env python3
"""Generate Task 397 samples from frozen canonical Raw inputs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-roster", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--ordinals", type=int, nargs="+")
    parser.add_argument(
        "--pipeline-commit",
        help="Optional assertion; must equal the producing checkout HEAD.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Development smoke tests only; never valid for formal publication.",
    )
    parser.add_argument(
        "--skip-raw-validation",
        action="store_true",
        help="Development smoke tests only; bypass the frozen full Raw inventory.",
    )
    return parser.parse_args()


def git(args: list[str], root: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> int:
    args = parse_args()
    task_root = Path(__file__).resolve().parents[1]
    repo_root = Path(git(["rev-parse", "--show-toplevel"], task_root))
    head = git(["rev-parse", "HEAD"], repo_root)
    if args.pipeline_commit and args.pipeline_commit != head:
        raise SystemExit("--pipeline-commit does not equal checkout HEAD")
    if not args.allow_dirty:
        status = git(["status", "--porcelain=v1", "--untracked-files=all"], repo_root)
        if status:
            raise SystemExit("formal generation requires a clean checkout")
    if args.skip_raw_validation and not args.allow_dirty:
        raise SystemExit("--skip-raw-validation requires --allow-dirty")
    if not args.skip_raw_validation and args.raw_inventory is None:
        raise SystemExit("formal generation requires --raw-inventory")

    sys.path.insert(0, str(task_root))
    from src.pipeline.pipeline import generate

    summary = generate(
        raw_root=args.raw_root.resolve(),
        source_roster=args.source_roster.resolve(),
        raw_inventory=args.raw_inventory.resolve() if args.raw_inventory else None,
        output_root=args.output_dir.resolve(),
        commit=head,
        num_samples=args.num_samples,
        ordinals=args.ordinals,
        verify_raw=not args.skip_raw_validation,
    )
    summary["pipeline_commit"] = head
    summary["formal"] = not args.allow_dirty and not args.skip_raw_validation
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
