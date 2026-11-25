#!/usr/bin/env python3
"""Select the frozen eight-sample Task_238 Gate B coverage set."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import TASK_ID, TASK_NAME
from src.pipeline.selection import select_validation_records
from src.pipeline.source import load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing selection report")
    manifest_bytes = args.manifest.read_bytes()
    samples = select_validation_records(load_manifest(args.manifest))
    report = {
        "schema_version": "task238-validation-selection/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sample_count": len(samples),
        "source_ids": [sample["source_id"] for sample in samples],
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
