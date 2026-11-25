#!/usr/bin/env python3
"""Standard Task_289 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.manifest import load_gate_b_selection  # noqa: E402
from src.pipeline.pipeline import Task289Pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "selected_manifest_v3.json"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--source-ids", nargs="+")
    selection.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--output-s3-prefix")
    parser.add_argument("--cleanup-uploaded", action="store_true")
    parser.add_argument("--aws-profile")
    args = parser.parse_args()
    commit = resolve_clean_commit(ROOT.parents[2])
    session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
    pipeline = Task289Pipeline(
        args.manifest,
        args.output,
        commit=commit,
        s3_client=session.client("s3"),
        output_s3_prefix=args.output_s3_prefix,
        cleanup_uploaded=args.cleanup_uploaded,
    )
    source_ids = args.source_ids
    if args.selection:
        selected = load_gate_b_selection(args.selection, pipeline.manifest)
        source_ids = [candidate["source_id"] for candidate in selected]
    result = pipeline.run(num_samples=args.num_samples, source_ids=source_ids)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
