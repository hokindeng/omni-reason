#!/usr/bin/env python3
"""Generate canonical Task 318 TV2V samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core import resolve_clean_commit
from pipeline.pipeline import Task318Pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--reds-root", type=Path, required=True)
    parser.add_argument("--flare-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices", type=int, nargs="*")
    parser.add_argument("--commit")
    arguments = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if arguments.commit is not None and arguments.commit != commit:
        raise ValueError("--commit must equal the clean repository HEAD")
    pipeline = Task318Pipeline(
        candidate_manifest=arguments.candidate_manifest,
        reds_root=arguments.reds_root,
        flare_root=arguments.flare_root,
        output=arguments.output,
        commit=commit,
    )
    result = pipeline.run(
        num_samples=arguments.num_samples,
        candidate_indices=arguments.candidate_indices,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
