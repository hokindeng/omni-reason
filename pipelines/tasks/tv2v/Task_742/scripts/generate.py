#!/usr/bin/env python3
from pathlib import Path
import argparse
import json
import os
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from core.base import resolve_clean_commit
from src.pipeline.pipeline import generate
from src.pipeline.source import load_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path(os.environ.get("TASK742_SOURCE_MANIFEST", "source-manifest.json")))
    parser.add_argument("--output", type=Path, default=Path(os.environ.get("TASK742_OUTPUT_DIR", "output")))
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("TASK742_CACHE_DIR", "source-cache")))
    parser.add_argument("--scope", choices=("validation", "full"), default="validation")
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 1: parser.error("--num-samples must be positive")
    repository = next(parent for parent in TASK_ROOT.parents if (parent / ".git").exists())
    commit = resolve_clean_commit(repository)
    manifest = load_manifest(args.manifest, args.scope)
    print(json.dumps(generate(manifest, args.output, args.cache, commit, args.num_samples), indent=2))


if __name__ == "__main__": main()
