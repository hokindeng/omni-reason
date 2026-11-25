#!/usr/bin/env python3
"""Generate canonical Task 355 samples from a clean exact commit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import resolve_clean_commit  # noqa: E402
from pipeline.pipeline import Task355Pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ordinals", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--commit")
    arguments = parser.parse_args()
    commit = arguments.commit or resolve_clean_commit(ROOT.parents[2])
    result = Task355Pipeline(
        arguments.inventory, arguments.raw_cache, arguments.output, commit=commit
    ).run(arguments.ordinals, workers=arguments.workers)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
