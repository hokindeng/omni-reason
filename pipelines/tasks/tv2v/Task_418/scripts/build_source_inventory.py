#!/usr/bin/env python3
"""Build the approved 30-window anonymous NOAA source census."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import s3fs

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import INVENTORY_RELATIVE_PATH, SOURCE_BUCKET  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    pair_window,
    planned_windows,
    source_object_from_listing,
    source_prefixes_for_window,
    write_inventory,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=TASK_ROOT / INVENTORY_RELATIVE_PATH)
    args = parser.parse_args()
    filesystem = s3fs.S3FileSystem(anon=True)
    candidates = []
    for position, window in enumerate(planned_windows(), start=1):
        objects = []
        for prefix in source_prefixes_for_window(window["start"]):
            for item in filesystem.ls(f"{SOURCE_BUCKET}/{prefix}", detail=True):
                value = source_object_from_listing(item)
                if value is not None:
                    objects.append(value)
        candidate = pair_window(window, objects)
        candidates.append(candidate)
        print(f"[{position:02d}/30] {candidate.source_sample_id}: {len(candidate.frame_pairs)} pairs", flush=True)
    result = write_inventory(args.output, candidates, census_tool=f"s3fs/{s3fs.__version__}")
    print(f"inventory={args.output}")
    print(f"digest={result['inventory_digest']}")
    print(f"objects={result['source_object_count']} bytes={result['source_bytes']}")


if __name__ == "__main__":
    main()
