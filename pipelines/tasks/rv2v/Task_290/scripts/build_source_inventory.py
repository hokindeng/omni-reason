#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    DEFAULT_ARCHIVE,
    DEFAULT_INVENTORY,
    EXPECTED_SCENES,
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_SHA256,
)
from src.pipeline.inventory import build_source_inventory  # noqa: E402
from src.pipeline.source import ensure_raw_archive  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--expected-archive-bytes", type=int, default=RAW_ARCHIVE_BYTES)
    parser.add_argument("--expected-archive-sha256", default=RAW_ARCHIVE_SHA256)
    parser.add_argument("--expected-scenes", type=int, default=EXPECTED_SCENES)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    if not args.archive.exists():
        if args.no_download:
            parser.error("archive is absent and --no-download was supplied")
        ensure_raw_archive(args.archive)
    result = build_source_inventory(
        args.archive,
        args.output,
        expected_archive_bytes=args.expected_archive_bytes,
        expected_archive_sha256=args.expected_archive_sha256,
        expected_scenes=args.expected_scenes,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
