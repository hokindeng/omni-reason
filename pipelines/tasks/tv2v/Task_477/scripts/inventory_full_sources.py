#!/usr/bin/env python3
"""Build the exact target-blind Task_477 Full candidate-pool source plan."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (
    ABI_PRODUCT,
    EXPECTED_CANDIDATE_POOL_SHA256,
    EXPECTED_ELIGIBLE_CAPACITY,
    EXPECTED_POOL_RAW_BYTES,
    EXPECTED_POOL_RAW_OBJECTS,
    FRAMES,
    GLM_FILES_PER_FRAME,
    GLM_PRODUCT,
    SOURCE_BUCKET,
)
from src.pipeline.selection import canonical_bytes, parse_goes_start, sha256_file
from src.pipeline.source_plan import validate_source_plan


def illumination(hour: int) -> str:
    if 15 <= hour <= 22:
        return "day"
    if 3 <= hour <= 10:
        return "night"
    return "transition"


def nominal_abi_slot(key: str) -> datetime:
    stamp = parse_goes_start(key)
    return stamp.replace(second=0, microsecond=0) - timedelta(minutes=stamp.minute % 5)


def list_day(client: object, product: str, day: str) -> list[dict[str, object]]:
    date = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    rows: list[dict[str, object]] = []
    paginator = client.get_paginator("list_objects_v2")
    for hour in range(24):
        prefix = f"{product}/{date:%Y}/{date:%j}/{hour:02d}/"
        for page in paginator.paginate(Bucket=SOURCE_BUCKET, Prefix=prefix):
            for item in page.get("Contents", []):
                key = str(item["Key"])
                if product == ABI_PRODUCT and "-M6C13_G16_" not in key:
                    continue
                rows.append(
                    {
                        "key": key,
                        "size": int(item["Size"]),
                        "etag": str(item["ETag"]).strip('"'),
                    }
                )
    return rows


def candidate(
    row: dict[str, str], abi: dict[datetime, str], glm: dict[datetime, str]
) -> dict[str, object]:
    start = datetime.fromisoformat(
        row["target_interval_start_utc"].replace("Z", "+00:00")
    )
    candidate_ordinal = int(row["candidate_ordinal"])
    abi_keys = [
        abi[start + timedelta(minutes=5 * index)] for index in range(FRAMES)
    ]
    glm_keys = [
        glm[start + timedelta(seconds=20 * index)]
        for index in range(FRAMES * GLM_FILES_PER_FRAME)
    ]
    proxy = illumination(start.hour)
    tile = int(row["tile_index"])
    return {
        "candidate_id": row["candidate_id"],
        "candidate_ordinal": candidate_ordinal,
        "initial_role": row["initial_role"],
        "split": row["split"],
        "source_day": row["source_day"],
        "start_slot": int(row["start_slot"]),
        "start_utc": row["target_interval_start_utc"],
        "end_utc_exclusive": row["target_interval_end_utc_exclusive"],
        "illumination_proxy": proxy,
        "tile_index": tile,
        "strata": [row["split"], proxy, f"tile-{tile}"],
        "selection_reason": (
            "Availability-only candidate pool and candidate ordinal modulo four "
            "tile were frozen before input-only content QC; no GLM value, FED "
            "activity, target render, or random reroll participates."
        ),
        "viewing_cues": [
            f"Input is the synchronized {FRAMES}-frame ABI Band 13 cloud sequence.",
            "Target is footprint-weighted observed GLM FED on the same slots and tile.",
        ],
        "abi_keys": abi_keys,
        "glm_keys": glm_keys,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-pool",
        type=Path,
        default=TASK_ROOT / "verification/full_candidate_pool.csv",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite source plan: {args.output}")
    if sha256_file(args.candidate_pool) != EXPECTED_CANDIDATE_POOL_SHA256:
        raise SystemExit("frozen candidate-pool SHA-256 mismatch")
    with args.candidate_pool.open("r", encoding="utf-8", newline="") as handle:
        pool = list(csv.DictReader(handle))
    if len(pool) != EXPECTED_ELIGIBLE_CAPACITY:
        raise SystemExit(
            f"candidate pool must contain exactly {EXPECTED_ELIGIBLE_CAPACITY:,} rows"
        )
    days = sorted({row["source_day"] for row in pool})
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    listed: dict[str, dict[str, object]] = {}
    abi: dict[datetime, str] = {}
    glm: dict[datetime, str] = {}
    for day in days:
        for row in list_day(client, ABI_PRODUCT, day) + list_day(
            client, GLM_PRODUCT, day
        ):
            key = str(row["key"])
            if key in listed:
                raise ValueError(f"duplicate public listing key: {key}")
            listed[key] = row
            mapping = abi if key.startswith(f"{ABI_PRODUCT}/") else glm
            stamp = nominal_abi_slot(key) if mapping is abi else parse_goes_start(key)
            if stamp in mapping:
                raise ValueError(f"ambiguous source timestamp: {stamp.isoformat()}")
            mapping[stamp] = key
    candidates = [candidate(row, abi, glm) for row in pool]
    referenced = {
        key for row in candidates for key in row["abi_keys"] + row["glm_keys"]
    }
    objects = [listed[key] for key in sorted(referenced)]
    if len(objects) != EXPECTED_POOL_RAW_OBJECTS:
        raise ValueError(
            f"candidate-pool Raw object count drift: {len(objects)} != "
            f"{EXPECTED_POOL_RAW_OBJECTS}"
        )
    total_bytes = sum(int(row["size"]) for row in objects)
    if total_bytes != EXPECTED_POOL_RAW_BYTES:
        raise ValueError(
            f"candidate-pool Raw byte count drift: {total_bytes} != "
            f"{EXPECTED_POOL_RAW_BYTES}"
        )
    plan = {
        "schema": "task477-full-source-pool/2",
        "task": {
            "id": "Task_477",
            "name": "goes_ir_to_lightning_flash_extent_density",
        },
        "source": {"bucket": SOURCE_BUCKET, "access": "public unsigned S3"},
        "census": {
            "eligible_capacity": EXPECTED_ELIGIBLE_CAPACITY,
            "primary": 10_000,
            "reserve": 600,
            "candidate_pool_sha256": EXPECTED_CANDIDATE_POOL_SHA256,
        },
        "selection_policy": (
            "freeze all availability-only candidates and candidate tiles first; "
            "within each exclusive-day split, exclude only candidates failing the "
            "frozen input/source quality policy, then take the chronological first "
            "primary quota and next reserve quota; no GLM value, FED activity, "
            "target render, failed generation, or random reroll participates"
        ),
        "candidate_count": len(candidates),
        "object_count": len(objects),
        "total_bytes": total_bytes,
        "listing_inventory_sha256": hashlib.sha256(
            canonical_bytes(objects)
        ).hexdigest(),
        "candidates": candidates,
        "objects": objects,
    }
    validate_source_plan(plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    temporary.rename(args.output)
    print(
        json.dumps(
            {
                key: plan[key]
                for key in (
                    "candidate_count",
                    "object_count",
                    "total_bytes",
                    "listing_inventory_sha256",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
