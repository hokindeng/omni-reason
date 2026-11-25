#!/usr/bin/env python3
"""Build the immutable full candidate inventory and Gate B selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ROOT))

from src.archive_inventory import (
    build_inventory,
    list_split_archive,
    listed_paths,
    select_gate_b,
    write_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--source-archive-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    listing = list_split_archive(args.archive)
    entries = build_inventory(listed_paths(listing))
    selected = select_gate_b(entries)
    write_manifest(
        args.output, entries, selected, args.source_archive_sha256
    )
    print(json.dumps({
        "candidate_count": len(entries),
        "gate_b_count": len(selected),
        "gate_b_sample_ids": [entry.sample_id for entry in selected],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
