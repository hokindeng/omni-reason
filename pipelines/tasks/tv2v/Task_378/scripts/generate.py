#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import PIPELINE_VERSION  # noqa: E402
from src.pipeline.pipeline import generate_many  # noqa: E402
from src.pipeline.source import file_sha256, load_inventory  # noqa: E402


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--ordinals", type=int, nargs="+")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    if len(args.pipeline_commit) != 40:
        raise ValueError("--pipeline-commit must be a full 40-character SHA")
    head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    if not args.allow_dirty and (dirty or head != args.pipeline_commit):
        raise ValueError("formal generation requires clean exact producing commit")

    inventory_record, candidates = load_inventory(args.inventory)
    if args.num_samples is not None:
        if args.num_samples < 1:
            raise ValueError("--num-samples must be positive")
        selected = candidates[: args.num_samples]
    else:
        requested = args.ordinals
        if requested != sorted(set(requested)):
            raise ValueError("--ordinals must be unique and sorted")
        by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
        missing = [ordinal for ordinal in requested if ordinal not in by_ordinal]
        if missing:
            raise ValueError(f"unknown ordinals: {missing}")
        selected = tuple(by_ordinal[ordinal] for ordinal in requested)

    started = datetime.now(timezone.utc).isoformat()
    generation = generate_many(
        selected, args.source_root, args.output_root, args.pipeline_commit
    )
    samples = generation["samples"]
    sources = generation["sources"]
    excluded = [item for item in sources if item["status"] == "excluded"]
    report = {
        "schema_version": "task378-generation-run/2",
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": args.pipeline_commit,
        "dirty_override": args.allow_dirty,
        "inventory_sha256": file_sha256(args.inventory),
        "logical_inventory_sha256": inventory_record["logical_inventory_sha256"],
        "selected_ordinals": [candidate.ordinal for candidate in selected],
        "source_count": len(sources),
        "excluded_source_count": len(excluded),
        "sample_count": len(samples),
        "started_at": started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "samples": samples,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
