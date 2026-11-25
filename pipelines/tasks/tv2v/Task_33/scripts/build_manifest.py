#!/usr/bin/env python3
"""Build Task 33's pre-media candidate and rejection manifests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.vector import PipelineError, _write_jsonl, build_candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Build unambiguous VECTOR action-order candidates without reading video media.")
    parser.add_argument("--annotations-root", required=True, type=Path)
    parser.add_argument("--class-map", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--rejections-path", required=True, type=Path)
    args = parser.parse_args()
    try:
        candidates, rejections = build_candidates(args.annotations_root, args.class_map)
        _write_jsonl(args.output_manifest, candidates)
        _write_jsonl(args.rejections_path, rejections)
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"accepted": len(candidates), "rejected": len(rejections), "manifest": str(args.output_manifest), "rejections": str(args.rejections_path)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
