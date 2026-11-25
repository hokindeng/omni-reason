#!/usr/bin/env python3
"""Build the complete frozen Task_454 Full selection on approved compute."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import boto3


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.pipeline import build_full_selection, canonical_bytes  # noqa: E402


def write_new_or_exact(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and path.read_bytes() == payload:
            return
        raise FileExistsError(f"refusing to overwrite different Full selection: {path}")
    with path.open("xb") as handle:
        handle.write(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    s3 = boto3.client("s3", region_name="us-east-2")
    document = build_full_selection(
        s3=s3,
        cache_root=args.cache_root.resolve(),
    )
    payload = canonical_bytes(document)
    output = args.output.resolve()
    write_new_or_exact(output, payload)
    print(
        json.dumps(
            {
                "event": "full_selection_complete",
                "candidate_count": document["candidate_count"],
                "eligible_count": document["eligible_count"],
                "exclusion_count": document["exclusion_count"],
                "selection_sha256": hashlib.sha256(payload).hexdigest(),
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
