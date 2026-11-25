#!/usr/bin/env python3
"""Generate deterministic Task 276 four-file samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core.base import resolve_clean_commit  # noqa: E402
from pipeline.pipeline import generate  # noqa: E402
from pipeline.source import load_unified_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--pipeline-commit")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    commit = resolve_clean_commit(REPOSITORY)
    if args.pipeline_commit is not None and args.pipeline_commit != commit:
        parser.error("--pipeline-commit must equal clean HEAD")
    records = load_unified_manifest(args.manifest)
    print(json.dumps(generate(records, args.raw_root, args.output, commit, args.num_samples), sort_keys=True))


if __name__ == "__main__":
    main()
