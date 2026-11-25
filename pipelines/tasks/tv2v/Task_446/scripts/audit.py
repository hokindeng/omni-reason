#!/usr/bin/env python3
"""Audit generated Task 446 sample directories."""

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from src.pipeline.inventory import load_inventory
from src.pipeline.media import validate_sample_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    _, candidates = load_inventory(args.inventory, require_complete=False)
    by_id = {row.sample_id: row for row in candidates}
    directories = sorted(item for item in args.output_root.iterdir() if item.is_dir())
    if not directories: raise SystemExit("no sample directories found")
    results = []
    for directory in directories:
        candidate = by_id.get(directory.name)
        if candidate is None: raise ValueError(f"unknown sample: {directory.name}")
        metadata, left, _ = validate_sample_directory(directory, expected_commit=args.expected_commit,
                                                       expected_prompt=candidate.selected_instruction)
        if metadata["optional"]["archive_version_id"] != candidate.archive_version_id: raise ValueError("VersionId differs")
        results.append({"sample_id": directory.name, "frames": left.num_frames, "fps": left.fps,
                        "geometry": [left.width, left.height]})
    print(json.dumps({"status": "PASS", "sample_count": len(results), "samples": results}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
