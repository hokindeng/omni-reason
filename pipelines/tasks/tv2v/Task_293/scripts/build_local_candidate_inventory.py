#!/usr/bin/env python3
"""Build a bounded non-formal Task 293 geometric candidate census."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.census import build_local_candidate_inventory  # noqa: E402
from src.pipeline.manifests import (  # noqa: E402
    load_source_manifest,
    ordered_json_bytes,
)


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--expected-source-manifest-sha256", required=True)
    parser.add_argument(
        "--max-candidates",
        type=positive_integer,
        required=True,
        help="fail before enumeration if the exact geometric count exceeds this budget",
    )
    arguments = parser.parse_args(argv)
    source = load_source_manifest(arguments.source_manifest, require_formal=False)
    if arguments.expected_source_manifest_sha256 != source.source_manifest_sha256:
        raise ValueError("source manifest differs from the expected digest")
    inventory = build_local_candidate_inventory(
        source,
        max_candidates=arguments.max_candidates,
    )
    sys.stdout.buffer.write(ordered_json_bytes(inventory) + b"\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
