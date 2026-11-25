#!/usr/bin/env python3
"""Standard Task_565 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task565Pipeline
from src.pipeline.config import (
    CENSUS_KEY,
    CENSUS_SHA256,
    CENSUS_VERSION_ID,
    RAW_BUCKET,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.source import load_census


def download_census(path: Path) -> None:
    import boto3

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    boto3.client("s3", region_name="us-east-2").download_file(
        RAW_BUCKET,
        CENSUS_KEY,
        str(temporary),
        ExtraArgs={"VersionId": CENSUS_VERSION_ID},
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--selection", type=Path)
    parser.add_argument("--census", type=Path, default=ROOT / ".cache" / "census.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--raw-root", type=Path)
    args = parser.parse_args()
    if not args.census.exists():
        if args.raw_root is not None:
            parser.error("--census is required with --raw-root")
        download_census(args.census)
    census = load_census(args.census)
    samples = None
    if args.selection is not None:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if (
            selection.get("schema_version") != "task565-validation-selection/1"
            or selection.get("task") != {"id": TASK_ID, "name": TASK_NAME}
            or selection.get("source_census_sha256") != CENSUS_SHA256
        ):
            parser.error("selection does not bind the frozen Task_565 census")
        samples = selection.get("samples")
        if (
            not isinstance(samples, list)
            or not samples
            or selection.get("sample_count") != len(samples)
        ):
            parser.error("selection has invalid samples")
    commit = resolve_clean_commit(ROOT.parents[2])
    result = Task565Pipeline(
        census, args.output, commit=commit, raw_root=args.raw_root
    ).run(num_samples=args.num_samples, selection=samples)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
