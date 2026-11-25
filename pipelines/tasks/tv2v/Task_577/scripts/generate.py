#!/usr/bin/env python3
from pathlib import Path
import argparse
import json
import os
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from core.base import resolve_clean_commit
from src.pipeline.pipeline import generate, load_manifest


def main():
    p = argparse.ArgumentParser(description="Generate version-bound Wild-SDG native RGB to publisher-depth samples")
    p.add_argument("--manifest", type=Path, default=os.environ.get("TASK577_SOURCE_MANIFEST", "source-manifest.json"))
    p.add_argument("--output", type=Path, default=os.environ.get("TASK577_OUTPUT_DIR", "output"))
    p.add_argument("--cache", type=Path, default=os.environ.get("TASK577_CACHE_DIR", "source-cache"))
    p.add_argument("--scope", choices=("validation", "full"), default="validation")
    p.add_argument("--num-samples", type=int)
    args = p.parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        p.error("--num-samples must be positive")
    repository = next(parent for parent in TASK_ROOT.parents if (parent / ".git").exists())
    commit = resolve_clean_commit(repository)
    manifest = load_manifest(args.manifest, args.scope)
    print(json.dumps(generate(manifest, args.output, args.cache, args.num_samples, commit), indent=2))


if __name__ == "__main__":
    main()
