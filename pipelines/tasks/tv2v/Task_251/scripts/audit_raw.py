#!/usr/bin/env python3
"""Audit the complete Task 251 Raw payload against its pinned inventory."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import boto3


VIEWS = (
    "observation.images.exterior_image_2_left",
    "observation.images.wrist_image_left",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument(
        "--prefix",
        default="raw/taxonomy/Task_251_real_robot_cross_view_translation/",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inventory_bytes = args.inventory.read_bytes()
    inventory_sha256 = hashlib.sha256(inventory_bytes).hexdigest()
    if inventory_sha256 != args.inventory_sha256:
        raise SystemExit("inventory SHA-256 mismatch")

    expected: dict[str, int] = {}
    episodes: dict[str, set[str]] = {}
    for raw_line in inventory_bytes.splitlines():
        row = json.loads(raw_line)
        key = args.prefix + row["path"]
        if key in expected:
            raise SystemExit(f"duplicate inventory key: {key}")
        expected[key] = row["bytes"]
        view = row["path"].split("/")[-2]
        episode = row["path"].rsplit("/", 1)[-1]
        episodes.setdefault(episode, set()).add(view)

    if not episodes or any(views != set(VIEWS) for views in episodes.values()):
        raise SystemExit("inventory contains missing or unpaired views")

    s3 = boto3.client("s3", region_name="us-east-2")
    observed: dict[str, int] = {}
    auxiliary_objects = 0
    auxiliary_bytes = 0
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=args.bucket, Prefix=args.prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key.startswith(args.prefix + "videos/"):
                if key in observed:
                    raise SystemExit(f"duplicate S3 listing key: {key}")
                observed[key] = item["Size"]
            else:
                auxiliary_objects += 1
                auxiliary_bytes += item["Size"]

    missing = sorted(set(expected) - set(observed))
    unexpected = sorted(set(observed) - set(expected))
    size_mismatches = sorted(
        {
            key: {"expected": expected[key], "observed": observed[key]}
            for key in set(expected) & set(observed)
            if expected[key] != observed[key]
        }.items()
    )
    result = {
        "schema_version": "task251-raw-audit/1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_inventory": {
            "sha256": inventory_sha256,
            "object_count": len(expected),
            "episode_pair_count": len(episodes),
            "total_bytes": sum(expected.values()),
        },
        "s3": {
            "bucket": args.bucket,
            "prefix": args.prefix,
            "payload_object_count": len(observed),
            "payload_bytes": sum(observed.values()),
            "auxiliary_object_count": auxiliary_objects,
            "auxiliary_bytes": auxiliary_bytes,
        },
        "comparison": {
            "missing_count": len(missing),
            "unexpected_count": len(unexpected),
            "size_mismatch_count": len(size_mismatches),
            "missing_first_20": missing[:20],
            "unexpected_first_20": unexpected[:20],
            "size_mismatches_first_20": [
                {"key": key, **sizes} for key, sizes in size_mismatches[:20]
            ],
        },
        "status": "PASS" if not missing and not unexpected and not size_mismatches else "FAIL",
    }
    encoded = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(encoded)
    print(json.dumps({
        "status": result["status"],
        "output": str(args.output),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "payload_object_count": len(observed),
        "payload_bytes": sum(observed.values()),
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "size_mismatch_count": len(size_mismatches),
    }, sort_keys=True))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
