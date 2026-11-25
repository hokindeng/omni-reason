#!/usr/bin/env python3
"""Standard Task_144 generation entry point."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import Task144Pipeline


def resolve_clean_commit() -> str:
    repository = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", repository, "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if dirty:
        raise RuntimeError("formal generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", repository, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError("unable to resolve a full lowercase pipeline commit")
    return commit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--source-ids",
        nargs="+",
        help="Generate named deterministic candidates for representative validation evidence.",
    )
    parser.add_argument(
        "--archive", type=Path, default=ROOT / ".cache" / "VIPSeg_20220621.zip"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    if not args.archive.exists():
        if not args.download_raw:
            parser.error(f"Raw archive not found: {args.archive}; pass --download-raw")
        Task144Pipeline.download_raw(args.archive)
    result = Task144Pipeline(
        args.archive,
        args.output,
        pipeline_commit=resolve_clean_commit(),
    ).run(args.num_samples, args.source_ids)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
