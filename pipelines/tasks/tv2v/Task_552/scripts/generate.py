#!/usr/bin/env python3
"""Generate Task_552 from a pinned candidate catalog and canonical Raw inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import PROJECT, REPOSITORY  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "validation-local")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT / "source-cache")
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--first-n", type=int)
    parser.add_argument("--gate-b", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY)
    result = generate(
        catalog_path=args.catalog,
        inventory_path=args.inventory,
        output_root=args.output_dir,
        cache_dir=args.cache_dir,
        archive_dir=args.archive_dir,
        commit=commit,
        gate_b=args.gate_b,
        first_n=args.first_n,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
