#!/usr/bin/env python3
"""Compute exact minimum Task_477 Raw bytes with only boundary-day listings."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (
    ABI_PRODUCT,
    EXPECTED_CENSUS_SHA256,
    FRAMES,
    GLM_FILES_PER_FRAME,
    GLM_PRODUCT,
    SOURCE_BUCKET,
)
from src.pipeline.selection import parse_goes_start, sha256_file

DAILY_SHA256 = "bfb65949663b8cefc881076b5f0abd5c8786ebdcaf22ee72f70b4cbbb5fdbb30"
CENSUS_SHA256 = EXPECTED_CENSUS_SHA256


def list_day(client: object, product: str, day: str) -> list[dict[str, object]]:
    date = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    rows = []
    paginator = client.get_paginator("list_objects_v2")
    for hour in range(24):
        prefix = f"{product}/{date:%Y}/{date:%j}/{hour:02d}/"
        for page in paginator.paginate(Bucket=SOURCE_BUCKET, Prefix=prefix):
            for item in page.get("Contents", []):
                key = str(item["Key"])
                if product == ABI_PRODUCT and "-M6C13_G16_" not in key:
                    continue
                rows.append({"key": key, "size": int(item["Size"])})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--census",
        type=Path,
        default=TASK_ROOT / "verification/full_census.csv",
    )
    parser.add_argument(
        "--daily-inventory",
        type=Path,
        default=TASK_ROOT / "verification/daily_inventory.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Raw summary: {args.output}")
    if sha256_file(args.census) != CENSUS_SHA256:
        raise SystemExit("frozen census SHA-256 mismatch")
    if sha256_file(args.daily_inventory) != DAILY_SHA256:
        raise SystemExit("daily inventory SHA-256 mismatch")
    with args.census.open("r", encoding="utf-8", newline="") as handle:
        census = list(csv.DictReader(handle))
    daily = {
        row["date"]: row
        for row in json.loads(args.daily_inventory.read_text(encoding="utf-8"))
    }
    required: dict[str, list[set[datetime]]] = defaultdict(lambda: [set(), set()])
    for row in census:
        start = datetime.fromisoformat(
            row["target_interval_start_utc"].replace("Z", "+00:00")
        )
        required[row["source_day"]][0].update(
            start + timedelta(minutes=5 * index) for index in range(FRAMES)
        )
        required[row["source_day"]][1].update(
            start + timedelta(seconds=20 * index)
            for index in range(FRAMES * GLM_FILES_PER_FRAME)
        )
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    total_bytes = 0
    boundary = []
    for day, (abi_slots, glm_slots) in sorted(required.items()):
        if len(abi_slots) == 288 and len(glm_slots) == 4320:
            row = daily[day]
            if (
                not row["complete"]
                or row["abi"]["count"] != 288
                or row["glm"]["count"] != 4320
            ):
                raise ValueError(f"frozen complete-day inventory drift: {day}")
            total_bytes += int(row["abi"]["bytes"]) + int(row["glm"]["bytes"])
            continue
        product_rows = {
            ABI_PRODUCT: list_day(client, ABI_PRODUCT, day),
            GLM_PRODUCT: list_day(client, GLM_PRODUCT, day),
        }
        selected_bytes = 0
        selected_counts = []
        for product, slots in (
            (ABI_PRODUCT, abi_slots),
            (GLM_PRODUCT, glm_slots),
        ):
            by_start = {}
            for item in product_rows[product]:
                stamp = parse_goes_start(str(item["key"]))
                if product == ABI_PRODUCT:
                    stamp = stamp.replace(second=0, microsecond=0) - timedelta(
                        minutes=stamp.minute % 5
                    )
                if stamp in by_start:
                    raise ValueError(f"ambiguous public source timestamp: {stamp}")
                by_start[stamp] = item
            missing = slots - set(by_start)
            if missing:
                first = min(missing).isoformat()
                raise ValueError(
                    f"boundary day has {len(missing)} missing {product} slots: "
                    f"{day}; first={first}"
                )
            count = len(slots)
            size = sum(int(by_start[stamp]["size"]) for stamp in slots)
            selected_counts.append(count)
            selected_bytes += size
        boundary.append(
            {
                "day": day,
                "abi_objects": selected_counts[0],
                "glm_objects": selected_counts[1],
                "bytes": selected_bytes,
            }
        )
        total_bytes += selected_bytes
    summary = {
        "schema": "task477-minimum-raw-summary/1",
        "result": "PASS",
        "source": f"s3://{SOURCE_BUCKET}/",
        "census_sha256": CENSUS_SHA256,
        "daily_inventory_sha256": DAILY_SHA256,
        "selected_utc_days": len(required),
        "full_days_reused_from_frozen_inventory": len(required) - len(boundary),
        "boundary_days_freshly_listed": boundary,
        "abi_objects": sum(len(value[0]) for value in required.values()),
        "glm_objects": sum(len(value[1]) for value in required.values()),
        "object_count": sum(
            len(value[0]) + len(value[1]) for value in required.values()
        ),
        "exact_minimum_bytes": total_bytes,
        "conservative_retain_all_bytes": 243_136_090_456,
        "working_disk_floor_bytes": 300_000_000_000,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"refusing to reuse temporary summary: {temporary}")
    temporary.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    temporary.rename(args.output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
