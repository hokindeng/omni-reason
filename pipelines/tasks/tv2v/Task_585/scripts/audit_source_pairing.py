#!/usr/bin/env python3
"""Audit exact LAIA weather archive identities and ordered frame pairing."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.inventory import load_inventory  # noqa: E402
from src.pipeline.media import sha256_file  # noqa: E402

FRAME_PATTERN = re.compile(r"_(\d{7})\.jpg$", re.IGNORECASE)


def frame_ids(path: Path) -> list[str]:
    with tarfile.open(path, "r:gz") as archive:
        result = [
            match.group(1)
            for member in archive.getmembers()
            if member.isfile() and (match := FRAME_PATTERN.search(member.name))
        ]
    if len(result) != len(set(result)):
        raise ValueError(f"duplicate frame IDs: {path.name}")
    return sorted(result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / "source_manifests/gate_b_source_inventory.json")
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    _, groups, _ = load_inventory(args.inventory)
    records = []
    for group in groups:
        clear_path = args.cache_root / Path(group.clear.key).name
        rain_path = args.cache_root / Path(group.rain.key).name
        if sha256_file(clear_path) != group.clear.sha256 or sha256_file(rain_path) != group.rain.sha256:
            raise ValueError(f"archive SHA-256 differs: {group.source_id}")
        clear_ids = frame_ids(clear_path)
        rain_ids = frame_ids(rain_path)
        if clear_ids != rain_ids or len(clear_ids) != group.frame_count:
            raise ValueError(f"weather frame identity differs: {group.source_id}")
        records.append({
            "source_id": group.source_id,
            "frame_count": len(clear_ids),
            "first_frame_id": clear_ids[0],
            "last_frame_id": clear_ids[-1],
            "paired": True,
        })
    print(json.dumps({"schema": "task585-source-pairing-audit/1", "groups": records}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

