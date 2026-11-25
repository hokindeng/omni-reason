#!/usr/bin/env python3
"""Generate or byte-verify the exact eight Task 301 Validation samples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.git import resolve_clean_commit
from core.sample import build_sample, verify_existing_sample
from src.archive_inventory import materialize
from src.config import SOURCE_ARCHIVE_SHA256
from src.gate_b import load_inventory

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def generation_commit(
    *, allow_dirty: bool, pipeline_commit: str | None
) -> str:
    if not allow_dirty:
        if pipeline_commit is not None:
            raise ValueError("--pipeline-commit is only valid with --allow-dirty")
        return resolve_clean_commit(REPOSITORY_ROOT)
    if pipeline_commit is None or not FULL_COMMIT.fullmatch(pipeline_commit):
        raise ValueError(
            "dirty smoke generation requires --pipeline-commit with 40 hex chars"
        )
    return pipeline_commit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--pipeline-commit")
    args = parser.parse_args()

    commit = generation_commit(
        allow_dirty=args.allow_dirty,
        pipeline_commit=args.pipeline_commit,
    )
    _, selected, source_sha = load_inventory(args.inventory)
    if source_sha != SOURCE_ARCHIVE_SHA256:
        raise ValueError("inventory source identity drift")
    args.output_root.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    verified: list[str] = []
    for entry in selected:
        candidate = materialize(entry, args.dataset_root)
        kwargs = {
            "candidate": candidate,
            "output_root": args.output_root,
            "pipeline_commit": commit,
            "source_archive_sha256": source_sha,
            "source_uri": args.source_uri,
        }
        sample = args.output_root / entry.sample_id
        if sample.exists():
            verify_existing_sample(**kwargs)
            verified.append(entry.sample_id)
        else:
            build_sample(**kwargs)
            generated.append(entry.sample_id)
    print(json.dumps({
        "pipeline_commit": commit,
        "sample_count": len(selected),
        "generated": generated,
        "verified_existing": verified,
        "output_root": str(args.output_root),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
