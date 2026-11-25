#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import prepare_source  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index the official OC20 val_id source")
    parser.add_argument("--source-archive", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--inventory", required=True)
    args = parser.parse_args()
    result = prepare_source(
        args.source_archive,
        args.source_root,
        args.database,
        args.inventory,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
