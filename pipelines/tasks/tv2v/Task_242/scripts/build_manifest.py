#!/usr/bin/env python3
"""Build the frame-audited Task 242 JSONL manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.source import build_clean_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--max-events", type=int)
    parser.add_argument("--event-ids", help="comma-separated audit-only event IDs")
    parser.add_argument("--file-names", help="comma-separated audit-only VIL paths")
    args = parser.parse_args()
    if args.max_events is not None and args.max_events <= 0:
        parser.error("--max-events must be positive")
    if sum(bool(value) for value in (args.max_events, args.event_ids, args.file_names)) > 1:
        parser.error("--max-events, --event-ids, and --file-names are mutually exclusive")
    event_ids = set(args.event_ids.split(",")) if args.event_ids else None
    file_names = set(args.file_names.split(",")) if args.file_names else None
    result = build_clean_manifest(
        args.catalog,
        args.output,
        data_root=args.data_root,
        max_events=args.max_events,
        event_ids=event_ids,
        file_names=file_names,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
