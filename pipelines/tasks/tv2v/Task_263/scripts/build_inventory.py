#!/usr/bin/env python3
"""Build the resumable Task_263 object-eligibility inventory without videos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task263Pipeline
from src.pipeline.source import download_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / ".cache" / "selected_1000_manifest.json"
    )
    parser.add_argument("--archives", type=Path, default=ROOT / ".cache" / "archives")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-sources", type=int)
    parser.add_argument("--source-start", type=int)
    parser.add_argument("--source-end", type=int)
    parser.add_argument("--shards-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    if not args.manifest.exists():
        if not args.download_raw:
            parser.error(f"manifest not found: {args.manifest}; pass --download-raw")
        download_manifest(args.manifest)
    commit = resolve_clean_commit(ROOT.parents[2])
    pipeline = Task263Pipeline(
        args.manifest,
        args.archives,
        ROOT / "unused-inventory-output",
        commit=commit,
        download_raw=args.download_raw,
    )
    if args.finalize_only:
        if any(
            value is not None
            for value in (args.num_sources, args.source_start, args.source_end)
        ) or args.shards_only:
            parser.error("--finalize-only cannot be combined with source selection")
        payload = pipeline.finalize_inventory(args.output)
    else:
        payload = pipeline.build_inventory(
            args.output,
            num_sources=args.num_sources,
            source_start=args.source_start,
            source_end=args.source_end,
            finalize=not args.shards_only,
        )
    print(
        json.dumps(
            {
                "inventory": (
                    str(args.output / "inventory.json")
                    if "inventory_digest" in payload
                    else None
                ),
                "inventory_digest": payload.get("inventory_digest"),
                "counts": payload["counts"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
