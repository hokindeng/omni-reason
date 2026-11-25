#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import sys
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    MANIFEST_KEY,
    MANIFEST_SOURCE_PREFIX,
    RAW_BUCKET,
    REGION,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the immutable Task 298 DROID Raw manifest")
    parser.add_argument("--head-only", action="store_true")
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=REGION)
    head = s3.head_object(Bucket=RAW_BUCKET, Key=MANIFEST_KEY)
    manifest = json.loads(s3.get_object(Bucket=RAW_BUCKET, Key=MANIFEST_KEY)["Body"].read())
    records = manifest["manifest"]
    labs = collections.Counter(item["episode"].split("/")[3] for item in records)
    result = {
        "schema": "task298-raw-audit/1",
        "manifest_key": MANIFEST_KEY,
        "version_id": head.get("VersionId"),
        "etag": head["ETag"].strip('"'),
        "manifest_records": len(records),
        "complete_five_file_records": sum(item.get("files") == 5 for item in records),
        "payload_files": manifest["downloaded_files"],
        "payload_bytes": manifest["downloaded_bytes"],
        "labs": dict(sorted(labs.items())),
    }
    if not args.head_only:
        keys = set()
        paginator = s3.get_paginator("list_objects_v2")
        prefix = MANIFEST_KEY.rsplit("/", 1)[0] + "/"
        for page in paginator.paginate(Bucket=RAW_BUCKET, Prefix=prefix):
            keys.update(item["Key"] for item in page.get("Contents", []))
        metadata_keys = sorted(key for key in keys if "/metadata_" in key and key.endswith(".json"))
        complete_prefixes = {
            f"{prefix}{item['episode'][len(MANIFEST_SOURCE_PREFIX):]}"
            for item in records
            if item.get("files") == 5
            and isinstance(item.get("episode"), str)
            and item["episode"].startswith(MANIFEST_SOURCE_PREFIX)
        }

        def inspect(key: str) -> dict[str, object]:
            try:
                value = json.loads(s3.get_object(Bucket=RAW_BUCKET, Key=key)["Body"].read())
                lab = key[len(prefix):].split("/", 1)[0]
                task = value.get("current_task")
                camera_keys = []
                for role in ("ext1", "ext2"):
                    relative = value.get(f"{role}_mp4_path")
                    camera_keys.append(
                        f"{prefix}{lab}/{relative.lstrip('/')}" if isinstance(relative, str) else ""
                    )
                episode_prefix = key.rsplit("/", 1)[0] + "/"
                return {
                    "ok": episode_prefix in complete_prefixes
                    and value.get("success") is True and isinstance(task, str) and bool(task.strip())
                    and all(item in keys for item in camera_keys)
                    and f"{episode_prefix}trajectory.h5" in keys,
                    "lab": lab,
                    "manifest_complete": episode_prefix in complete_prefixes,
                    "task": isinstance(task, str) and bool(task.strip()),
                    "success": value.get("success") is True,
                    "cameras": all(item in keys for item in camera_keys),
                }
            except Exception:
                return {"ok": False, "lab": "unknown", "manifest_complete": False, "task": False,
                        "success": False, "cameras": False}

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            inspected = list(pool.map(inspect, metadata_keys))
        result["metadata_scan"] = {
            "metadata_objects": len(metadata_keys),
            "manifest_complete": sum(bool(item["manifest_complete"]) for item in inspected),
            "success_true": sum(bool(item["success"]) for item in inspected),
            "nonempty_current_task": sum(bool(item["task"]) for item in inspected),
            "both_external_cameras_present": sum(bool(item["cameras"]) for item in inspected),
            "source_eligible_episodes": sum(bool(item["ok"]) for item in inspected),
            "source_eligible_views": 2 * sum(bool(item["ok"]) for item in inspected),
            "eligible_by_lab": dict(sorted(collections.Counter(
                str(item["lab"]) for item in inspected if item["ok"]
            ).items())),
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
