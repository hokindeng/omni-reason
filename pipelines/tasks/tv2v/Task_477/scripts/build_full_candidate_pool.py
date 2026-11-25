#!/usr/bin/env python3
"""Freeze all 12-frame availability-only Task_477 source candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (
    ELIGIBLE_SPLIT_COUNTS as ELIGIBLE,
)
from src.pipeline.config import (
    FRAMES as FRAME_COUNT,
)
from src.pipeline.config import (
    PRIMARY_SPLIT_COUNTS as PRIMARY,
)
from src.pipeline.config import (
    RESERVE_SPLIT_COUNTS as RESERVE,
)
from src.pipeline.config import (
    SLOTS_PER_DAY,
)
from src.pipeline.config import (
    STRIDE_FRAMES as STRIDE_SLOTS,
)

TASK_ID = "Task_477"
TASK_NAME = "goes_ir_to_lightning_flash_extent_density"
REQUIRED_DAYS = {"train": 60, "val": 9, "test": 9}
DAILY_INVENTORY_SHA256 = (
    "bfb65949663b8cefc881076b5f0abd5c8786ebdcaf22ee72f70b4cbbb5fdbb30"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def window(split: str, day: str, start_slot: int) -> dict[str, object]:
    start = datetime.fromisoformat(day).replace(tzinfo=timezone.utc) + timedelta(
        minutes=5 * start_slot
    )
    end = start + timedelta(minutes=5 * FRAME_COUNT)
    return {
        "split": split,
        "source_day": day,
        "start_slot": start_slot,
        "frame_slots": ";".join(
            str(start_slot + index) for index in range(FRAME_COUNT)
        ),
        "target_interval_start_utc": start.isoformat().replace("+00:00", "Z"),
        "target_interval_end_utc_exclusive": end.isoformat().replace(
            "+00:00", "Z"
        ),
        "abi_frame_count": FRAME_COUNT,
        "glm_file_count": FRAME_COUNT * 15,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--daily-inventory",
        type=Path,
        default=TASK_ROOT / "verification/daily_inventory.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite candidate pool: {args.output}")
    if sha256_file(args.daily_inventory) != DAILY_INVENTORY_SHA256:
        raise ValueError("daily inventory digest mismatch")
    daily = json.loads(args.daily_inventory.read_text(encoding="utf-8"))
    complete_days = {
        split: [
            str(row["date"])
            for row in daily
            if row["split"] == split and row["complete"]
        ][: REQUIRED_DAYS[split]]
        for split in ("train", "val", "test")
    }
    for split, days in complete_days.items():
        if len(days) != REQUIRED_DAYS[split]:
            raise ValueError(f"insufficient frozen complete days for {split}")
    candidates = {
        split: [
            window(split, day, start_slot)
            for day in complete_days[split]
            for start_slot in range(
                0, SLOTS_PER_DAY - FRAME_COUNT + 1, STRIDE_SLOTS
            )
        ]
        for split in ("train", "val", "test")
    }
    for split, rows in candidates.items():
        if len(rows) != ELIGIBLE[split]:
            raise ValueError(f"eligible candidate count mismatch for {split}")
    ordered: list[dict[str, object]] = []
    next_ordinal = 0
    for split in ("train", "val", "test"):
        for split_ordinal, row in enumerate(candidates[split]):
            if split_ordinal < PRIMARY[split]:
                role = "primary"
            elif split_ordinal < PRIMARY[split] + RESERVE[split]:
                role = "reserve"
            else:
                role = "slack"
            ordered.append(
                {
                    **row,
                    "initial_role": role,
                    "candidate_ordinal": next_ordinal,
                    "tile_index": next_ordinal % 4,
                    "candidate_id": (
                        f"{TASK_ID}_{TASK_NAME}_candidate_{next_ordinal:09d}"
                    ),
                }
            )
            next_ordinal += 1
    if len(ordered) != sum(ELIGIBLE.values()) or next_ordinal != sum(
        ELIGIBLE.values()
    ):
        raise ValueError("candidate pool count or ordinal drift")
    if [int(row["candidate_ordinal"]) for row in ordered] != list(
        range(sum(ELIGIBLE.values()))
    ):
        raise ValueError("candidate pool ordinals are not continuous")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    with temporary.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    temporary.rename(args.output)
    print(
        json.dumps(
            {
                "schema": "task477-full-candidate-pool/1",
                "result": "PASS",
                "candidate_count": len(ordered),
                "split_counts": ELIGIBLE,
                "candidate_pool_sha256": sha256_file(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
