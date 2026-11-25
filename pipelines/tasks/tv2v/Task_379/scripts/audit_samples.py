#!/usr/bin/env python3
"""Independently revalidate generated Task 379 samples against Raw."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import Task379Pipeline  # noqa: E402
from src.pipeline.source import SEN12MSTestSource  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial-raw", action="store_true")
    args = parser.parse_args()
    source = SEN12MSTestSource(args.raw_root, allow_partial=args.allow_partial_raw)
    pipeline = Task379Pipeline(
        source=source, output_root=args.samples, commit=args.pipeline_commit
    )
    by_sample = {item.sample_id: item for item in pipeline.candidates}
    reports = []
    for directory in sorted(path for path in args.samples.iterdir() if path.is_dir()):
        if directory.name.startswith("."):
            raise ValueError(f"stale temporary directory: {directory}")
        candidate = by_sample.get(directory.name)
        if candidate is None:
            raise ValueError(f"unexpected sample directory: {directory}")
        selection = source.selection(candidate)
        if selection is None:
            raise ValueError(
                f"generated sample is no longer eligible: {directory.name}"
            )
        reports.append(pipeline.validate(directory, selection))
    if not reports:
        raise ValueError("sample audit is empty")
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("invalid pipeline commit")
    result = {
        "schema": "task379-sample-audit/1",
        "status": "PASS",
        "pipeline_commit": args.pipeline_commit,
        "sample_count": len(reports),
        "object_count": len(reports) * 4,
        "source_inventory_sha256": pipeline.source_inventory["inventory_sha256"],
        "reports": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
