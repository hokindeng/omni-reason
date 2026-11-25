#!/usr/bin/env python3
"""Build the frozen positive-only Task 367 candidate inventory."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    PipelineError,
    build_inventory,
    sha256_file,
    write_json,
    write_jsonl,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Task 367's strict positive-only 81-frame/stride-16 inventory."
    )
    parser.add_argument("--visible-annotations", required=True, type=Path)
    parser.add_argument("--amodal-annotations", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    try:
        records, summary = build_inventory(args.visible_annotations, args.amodal_annotations, args.splits)
        write_jsonl(args.output_manifest, records)
        summary["candidate_inventory_sha256"] = sha256_file(args.output_manifest)
        if args.summary:
            write_json(args.summary, summary)
    except (OSError, ValueError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
