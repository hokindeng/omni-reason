#!/usr/bin/env python3
"""Independently audit local Task 445 four-file samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import INVENTORY_RELATIVE_PATH  # noqa: E402
from src.pipeline.inventory import load_inventory  # noqa: E402
from src.pipeline.media import validate_sample_directory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / INVENTORY_RELATIVE_PATH)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    _, candidates = load_inventory(args.inventory)
    by_id = {row.sample_id: row for row in candidates}
    directories = sorted(item for item in args.output_root.iterdir() if item.is_dir())
    if not directories:
        raise SystemExit("no sample directories found")
    results = []
    for directory in directories:
        candidate = by_id.get(directory.name)
        if candidate is None:
            raise ValueError(f"unknown Task 445 sample: {directory.name}")
        metadata, input_facts, target_facts = validate_sample_directory(
            directory,
            expected_commit=args.expected_commit,
            expected_prompt=candidate.selected_instruction,
            full_decode=True,
        )
        optional = metadata["optional"]
        if optional["archive_version_id"] != candidate.archive_version_id:
            raise ValueError(f"source archive VersionId differs: {directory.name}")
        results.append(
            {
                "sample_id": directory.name,
                "semantic_tags": list(candidate.semantic_tags),
                "input_bytes": input_facts.size,
                "target_bytes": target_facts.size,
                "frames": input_facts.num_frames,
                "fps": input_facts.fps,
                "geometry": [input_facts.width, input_facts.height],
            }
        )
    print(json.dumps({"status": "PASS", "sample_count": len(results), "samples": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
