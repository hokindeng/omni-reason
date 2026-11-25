#!/usr/bin/env python3
"""Build the immutable Task 300 candidate manifest from version-verified Raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.candidates import (
    build_candidate_manifest,
    write_canonical_json,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--dense-cache", type=Path, required=True)
    parser.add_argument("--sparse-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    arguments = parser.parse_args()
    manifest = build_candidate_manifest(
        arguments.source_inventory,
        arguments.dense_cache,
        arguments.sparse_cache,
        concurrency=arguments.concurrency,
    )
    digest = write_canonical_json(manifest, arguments.output)
    print(
        json.dumps(
            {"output": str(arguments.output), "sha256": digest, **manifest["summary"]},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
