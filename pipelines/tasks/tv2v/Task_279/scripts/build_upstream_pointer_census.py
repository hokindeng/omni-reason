#!/usr/bin/env python3
"""Build Task 279's pointer-only census from a pinned local Git clone."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from src.pipeline.upstream_census import (
        EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256,
        build_upstream_pointer_census,
        write_new,
    )

    value = build_upstream_pointer_census(
        args.source_repo,
        args.sidecar,
        source_revision=args.source_revision,
    )
    if (
        value["upstream_pointer_census_sha256"]
        != EXPECTED_UPSTREAM_POINTER_CENSUS_SHA256
    ):
        raise ValueError(
            "rebuilt upstream pointer census differs from the reviewed trust anchor"
        )
    write_new(args.output, value)
    print(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, UnicodeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
