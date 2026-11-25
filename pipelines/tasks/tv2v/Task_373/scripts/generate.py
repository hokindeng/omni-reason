#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
from src.pipeline import generate  # noqa: E402
from src.pipeline.inventory import sha256_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory",
        type=Path,
        default=ROOT / "verification" / "source_inventory.json.gz",
    )
    parser.add_argument("--inventory-sha256")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "local_raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "local_output")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--raw-bindings", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    status = subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "status", "--porcelain", "--untracked-files=all"],
        text=True,
        encoding="utf-8",
    )
    if status and not args.allow_dirty:
        raise SystemExit("formal generation requires a clean task worktree")
    commit = args.pipeline_commit or subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
        text=True,
        encoding="utf-8",
    ).strip()
    inventory_sha256 = args.inventory_sha256 or sha256_file(args.inventory)
    ordinals = [int(item) for item in args.ordinals.split(",")] if args.ordinals else None
    result = generate(
        args.inventory,
        inventory_sha256,
        args.archive_root,
        args.output_dir,
        commit,
        args.num_samples,
        ordinals,
        args.raw_bindings,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
