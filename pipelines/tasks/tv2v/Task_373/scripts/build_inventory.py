#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.inventory import build_inventory, write_inventory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument(
        "--upstream-manifest",
        type=Path,
        default=ROOT / "verification" / "upstream_archives.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "verification" / "source_inventory.json.gz",
    )
    args = parser.parse_args()
    inventory = build_inventory(
        args.upstream_manifest, args.raw_manifest, args.archive_root
    )
    digest = write_inventory(args.output, inventory)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": digest,
                "sample_count": len(inventory["samples"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
