#!/usr/bin/env python3
"""Standard Task_145 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task145Pipeline
from src.pipeline.source import download_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--source-ids",
        nargs="+",
        help="Generate named frozen candidates while retaining their canonical sample indices.",
    )
    parser.add_argument(
        "--segment-indices",
        nargs="+",
        type=int,
        help="Generate only these deterministic temporal segment indices for each source.",
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / ".cache" / "selected_1000_manifest.json"
    )
    parser.add_argument("--archives", type=Path, default=ROOT / ".cache" / "archives")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument(
        "--download-raw",
        action="store_true",
        help="Selectively download the manifest and requested archives from canonical Raw S3.",
    )
    args = parser.parse_args()
    if not args.manifest.exists():
        if not args.download_raw:
            parser.error(f"manifest not found: {args.manifest}; pass --download-raw")
        download_manifest(args.manifest)
    commit = resolve_clean_commit(ROOT.parents[2])
    result = Task145Pipeline(
        args.manifest, args.archives, args.output,
        commit=commit, download_raw=args.download_raw
    ).run(args.num_samples, args.source_ids, args.segment_indices)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
