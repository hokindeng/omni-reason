#!/usr/bin/env python3
"""Build a deterministic Task 254 inventory from official extracted sequences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import build_inventory, scan_extracted_sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--sequence",
        action="append",
        default=[],
        metavar="SPLIT:VIDEO_ID",
        help="repeat for a bounded inventory; otherwise discover extracted sequences",
    )
    parser.add_argument("--complete-population", action="store_true")
    parser.add_argument("--inspect-all-geometry", action="store_true")
    return parser.parse_args()


def discover(raw_root: Path) -> list[tuple[str, str]]:
    root = raw_root / "3dod" if (raw_root / "3dod").is_dir() else raw_root
    result: list[tuple[str, str]] = []
    for split in ("Training", "Validation"):
        split_root = root / split
        if not split_root.is_dir():
            continue
        for directory in sorted(split_root.iterdir()):
            if directory.is_dir() and (directory / f"{directory.name}_frames").is_dir():
                result.append((split, directory.name))
    return result


def main() -> int:
    args = parse_args()
    identities: list[tuple[str, str]] = []
    for item in args.sequence:
        try:
            split, video_id = item.split(":", 1)
        except ValueError as error:
            raise SystemExit(f"invalid --sequence {item!r}; expected SPLIT:VIDEO_ID") from error
        identities.append((split, video_id))
    if not identities:
        identities = discover(args.raw_root)
    if not identities:
        raise SystemExit("no extracted ARKitScenes sequences found")
    rows = [
        scan_extracted_sequence(
            args.raw_root,
            split=split,
            video_id=video_id,
            inspect_all_geometry=args.inspect_all_geometry,
        )
        for split, video_id in identities
    ]
    inventory = build_inventory(rows, complete_population=args.complete_population)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "schema": inventory["schema"],
                "sequence_count": inventory["sequence_count"],
                "paired_frame_count": inventory["paired_frame_count"],
                "candidate_count": inventory["candidate_count"],
                "inventory_digest": inventory["inventory_digest"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
