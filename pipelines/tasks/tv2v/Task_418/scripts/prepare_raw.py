#!/usr/bin/env python3
"""Create or validate immutable native-value crop archives for the frozen Pilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import INVENTORY_RELATIVE_PATH  # noqa: E402
from src.pipeline.inventory import load_inventory, select_candidates  # noqa: E402
from src.pipeline.source import extract_raw_candidate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / INVENTORY_RELATIVE_PATH)
    parser.add_argument("--raw-root", type=Path, default=TASK_ROOT / "raw_subset")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--report", type=Path, default=TASK_ROOT / "reports" / "raw-preparation.json")
    args = parser.parse_args()
    inventory, candidates = load_inventory(args.inventory)
    selected = select_candidates(candidates, args.num_samples)
    records = []
    for position, candidate in enumerate(selected, start=1):
        def progress(done: int, total: int) -> None:
            print(
                f"[{position:02d}/{len(selected):02d}] {candidate.sample_id}: source pairs {done:02d}/{total:02d}",
                flush=True,
            )

        record = extract_raw_candidate(candidate, raw_root=args.raw_root, progress=progress)
        records.append({key: value for key, value in record.items() if key != "status"})
        print(f"[{position:02d}/{len(selected):02d}] {candidate.sample_id}: {record['status']} {record['bytes']} bytes", flush=True)
    report = {
        "schema": "task418-raw-preparation-audit/1",
        "inventory_digest": inventory["inventory_digest"],
        "sample_count": len(records),
        "raw_bytes": sum(record["bytes"] for record in records),
        "records": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        existing = json.loads(args.report.read_text(encoding="utf-8"))
        if existing != report:
            raise FileExistsError(f"refusing to overwrite differing report: {args.report}")
    else:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("sample_count", "raw_bytes")}, indent=2))


if __name__ == "__main__":
    main()
