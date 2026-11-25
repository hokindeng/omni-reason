#!/usr/bin/env python3
"""Build the deterministic Task 297 candidate inventory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.annotations import build_inventory, write_inventory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-root", type=Path, required=True)
    parser.add_argument("--frames-file", type=Path, required=True)
    parser.add_argument("--hand-contours-zip", type=Path, required=True)
    parser.add_argument("--endpoint-masks-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--video-id",
        action="append",
        dest="video_ids",
        help="Restrict engineering preflight to named videos; omit for full census.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inventory = build_inventory(
        annotations_root=args.annotations_root,
        frames_file=args.frames_file,
        hand_contours_zip=args.hand_contours_zip,
        endpoint_masks_zip=args.endpoint_masks_zip,
        selected_videos=set(args.video_ids) if args.video_ids else None,
    )
    write_inventory(inventory, args.output)
    print(
        f"PASS candidates={inventory['summary']['candidate_count']} "
        f"videos={inventory['summary']['video_count']} "
        f"digest={inventory['inventory_digest']}"
    )


if __name__ == "__main__":
    main()
