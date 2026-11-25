#!/usr/bin/env python3
"""Generate canonical Task 566 samples from a clean exact commit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import resolve_clean_commit  # noqa: E402
from pipeline.pipeline import Task566Pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ordinals", type=int, nargs="+")
    selection.add_argument("--first", type=int)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--allow-smoke-only", action="store_true")
    parser.add_argument("--commit")
    arguments = parser.parse_args()
    commit = arguments.commit or resolve_clean_commit(ROOT.parents[2])
    pipeline = Task566Pipeline(
        arguments.inventory,
        arguments.source_cache,
        arguments.output,
        commit=commit,
        allow_smoke_only=arguments.allow_smoke_only,
    )
    candidates = pipeline.candidates()
    if arguments.list:
        print(
            json.dumps(
                {
                    "schema_version": "task566-candidate-list/1",
                    "count": len(candidates),
                    "candidates": candidates,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    if arguments.first is not None:
        if arguments.first <= 0 or arguments.first > len(candidates):
            raise ValueError("--first must be within the eligible inventory")
        ordinals = list(range(arguments.first))
    else:
        ordinals = arguments.ordinals
    if not ordinals:
        raise ValueError("generation requires --ordinals or --first")
    print(json.dumps(pipeline.run(ordinals), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
