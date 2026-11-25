#!/usr/bin/env python3
"""Standard Task_238 generation entry point."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task238Pipeline, build_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--num-samples", type=int)
    selection_group.add_argument("--source-ids", nargs="+")
    selection_group.add_argument("--selection", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / ".cache" / "selected_1200.jsonl"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--download-raw", action="store_true")
    args = parser.parse_args()
    if not args.manifest.exists():
        if not args.download_raw:
            parser.error("selected Raw manifest is missing; pass --download-raw")
        result = build_manifest(args.manifest)
        print(json.dumps({"manifest": result}, sort_keys=True))
    source_ids = args.source_ids
    if args.selection is not None:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if (
            selection.get("schema_version") != "task238-validation-selection/1"
            or selection.get("task")
            != {"id": "Task_238", "name": "doodle_stroke_order_reconstruction"}
        ):
            parser.error("unsupported validation selection schema")
        observed_manifest_digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        if selection.get("manifest_sha256") != observed_manifest_digest:
            parser.error("validation selection does not bind this manifest")
        source_ids = selection.get("source_ids")
        if (
            not isinstance(source_ids, list)
            or not source_ids
            or not all(isinstance(source_id, str) and source_id for source_id in source_ids)
            or len(source_ids) != len(set(source_ids))
            or selection.get("sample_count") != len(source_ids)
        ):
            parser.error("validation selection has invalid source_ids")
    commit = resolve_clean_commit(ROOT.parents[2])
    result = Task238Pipeline(args.manifest, args.output, commit=commit).run(
        args.num_samples, source_ids
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
