#!/usr/bin/env python3
"""Standard Task_263 generation entry point."""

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


def source_object(value: str) -> tuple[str, int, str]:
    try:
        video_id, segment_text, uid = value.split(":", 2)
        segment_index = int(segment_text)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "expected VIDEO_ID:SEGMENT_INDEX:OBJECT_UID"
        ) from error
    if not video_id or not uid or segment_index < 0 or segment_index >= 1000:
        raise argparse.ArgumentTypeError(
            "expected a non-empty VIDEO_ID/OBJECT_UID and segment index in [0, 999]"
        )
    return video_id, segment_index, uid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument(
        "--source-objects",
        nargs="+",
        type=source_object,
        metavar="VIDEO_ID:SEGMENT_INDEX:OBJECT_UID",
        help="Generate exact eligible objects in canonical manifest/segment/annotation order.",
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / ".cache" / "selected_1000_manifest.json"
    )
    parser.add_argument("--archives", type=Path, default=ROOT / ".cache" / "archives")
    parser.add_argument(
        "--inventory", type=Path, default=ROOT / ".cache" / "inventory-v1.1.1.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    if not args.manifest.exists():
        if not args.download_raw:
            parser.error(f"manifest not found: {args.manifest}; pass --download-raw")
        download_manifest(args.manifest)
    commit = resolve_clean_commit(ROOT.parents[2])
    result = Task263Pipeline(
        args.manifest,
        args.archives,
        args.output,
        commit=commit,
        inventory=args.inventory,
        download_raw=args.download_raw,
    ).run(args.num_samples, args.source_objects)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
