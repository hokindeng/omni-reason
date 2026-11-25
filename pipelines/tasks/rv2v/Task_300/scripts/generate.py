#!/usr/bin/env python3
"""Generate canonical Task 300 samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import resolve_clean_commit
from pipeline.pipeline import Task300Pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--raw-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices", type=int, nargs="*")
    parser.add_argument("--commit")
    parser.add_argument("--download-raw", action="store_true")
    parser.add_argument("--aws-profile")
    parser.add_argument("--s3-output-prefix")
    arguments = parser.parse_args()
    commit = arguments.commit or resolve_clean_commit(ROOT.parents[2])
    pipeline = Task300Pipeline(
        source_inventory=arguments.source_inventory,
        candidate_manifest=arguments.candidate_manifest,
        raw_cache=arguments.raw_cache,
        output=arguments.output,
        commit=commit,
        download_raw=arguments.download_raw,
        aws_profile=arguments.aws_profile,
        s3_output_prefix=arguments.s3_output_prefix,
    )
    result = pipeline.run(
        num_samples=arguments.num_samples,
        candidate_indices=arguments.candidate_indices,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
