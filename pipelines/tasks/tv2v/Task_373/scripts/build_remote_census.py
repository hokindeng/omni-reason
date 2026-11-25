#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.inventory import write_inventory  # noqa: E402
from src.pipeline.remote_census import build_remote_census  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the pinned full-release TartanAir V2 front/fish census."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "verification" / "full_source_inventory.json.gz",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    census = build_remote_census(workers=args.workers)
    digest = write_inventory(args.output, census)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": digest,
                "archive_pair_count": census["archive_pair_count"],
                "candidate_count": census["candidate_count"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
