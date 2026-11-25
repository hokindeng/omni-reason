#!/usr/bin/env python3
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import generate

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--inventory-sha256", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--raw-cache", type=Path)
    p.add_argument("--num-samples", type=int)
    p.add_argument("--ordinals")
    p.add_argument("--pipeline-commit")
    p.add_argument("--allow-dirty", action="store_true")
    args = p.parse_args()
    if args.num_samples is not None and args.ordinals:
        p.error("--num-samples and --ordinals are mutually exclusive")
    if not args.allow_dirty and subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True):
        raise SystemExit("formal generation requires a clean task worktree")
    commit = args.pipeline_commit or subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    print(json.dumps(generate(args.inventory, args.inventory_sha256, args.output_dir, commit,
                              args.num_samples, ordinals, args.raw_cache), indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
