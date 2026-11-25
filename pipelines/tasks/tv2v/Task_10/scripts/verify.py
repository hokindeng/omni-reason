#!/usr/bin/env python3
"""Validate one or more locally generated Task 10 four-file samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import validate_task_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--sample-ids", default=None, help="optional comma-separated sample IDs")
    args = parser.parse_args()
    if args.sample_ids:
        paths = [args.output_root / value.strip() for value in args.sample_ids.split(",") if value.strip()]
    else:
        paths = sorted(path for path in args.output_root.glob("Task_10_sports_analysis_[0-9]*") if path.is_dir())
    if not paths:
        raise SystemExit("no sample directories selected")
    records = []
    for path in paths:
        metadata = validate_task_sample(path)
        records.append({
            "sample_id": metadata["sample_id"],
            "source": metadata["source"]["dataset"],
            "unit_id": metadata["source"]["sample_id"],
            "fingerprint": metadata["identity"]["sample_fingerprint"],
        })
    print(json.dumps({"validated": len(records), "samples": records}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
