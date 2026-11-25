#!/usr/bin/env python3
"""Independently validate every declared Task 355 sample directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from pipeline.media import audit_pair  # noqa: E402
from pipeline.pipeline import Task355Pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    arguments = parser.parse_args()
    pipeline = Task355Pipeline(
        arguments.inventory, arguments.samples / "_raw-unused", arguments.samples, commit=arguments.commit
    )
    records = []
    for directory in sorted(path for path in arguments.samples.iterdir() if path.is_dir() and not path.name.startswith("_")):
        pipeline.validate_task_sample(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        result = audit_pair(
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            metadata["optional"]["caption_card_height"],
        )
        records.append({"sample_id": directory.name, **result})
    if not records:
        raise ValueError("audit found no samples")
    print(json.dumps({"schema_version": "task355-audit/1", "sample_count": len(records), "samples": records}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
