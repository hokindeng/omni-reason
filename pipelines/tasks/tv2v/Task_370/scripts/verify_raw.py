#!/usr/bin/env python3
"""Stream and hash every exact-version Task 370 Raw object."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import write_json_create_only  # noqa: E402


def verify(row: dict[str, Any]) -> dict[str, Any]:
    prefix = "s3://__OMNI_TV2V_BUCKET__/"
    uri = row["uri"]
    if not uri.startswith(prefix):
        raise ValueError(f"unexpected Raw URI: {uri}")
    key = uri.removeprefix(prefix)
    client = boto3.client("s3")
    response = client.get_object(
        Bucket="__OMNI_TV2V_BUCKET__", Key=key, VersionId=row["version_id"]
    )
    digest = hashlib.sha256()
    byte_count = 0
    body = response["Body"]
    try:
        for chunk in iter(lambda: body.read(1024 * 1024), b""):
            digest.update(chunk)
            byte_count += len(chunk)
    finally:
        body.close()
    observed = digest.hexdigest()
    if (byte_count, observed) != (row["size_bytes"], row["sha256"]):
        raise ValueError(f"exact-version Raw readback differs: {uri}")
    return {
        "key": row["key"],
        "uri": uri,
        "version_id": row["version_id"],
        "size_bytes": byte_count,
        "sha256": observed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify exact Task 370 Raw versions.")
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        inventory = json.loads(args.source_inventory.read_text(encoding="utf-8"))
        if inventory.get("state") != "immutable-s3":
            raise ValueError("source inventory is not immutable-s3")
        rows = inventory.get("objects")
        if not isinstance(rows, list) or not rows:
            raise ValueError("source inventory contains no objects")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            verified = list(executor.map(verify, rows))
        payload = {
            "schema_version": "task-370-raw-readback/1",
            "source_inventory_sha256": inventory["source_inventory_sha256"],
            "object_count": len(verified),
            "total_bytes": sum(row["size_bytes"] for row in verified),
            "objects": verified,
        }
        write_json_create_only(args.output, payload)
    except (OSError, ValueError, KeyError, ClientError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {key: payload[key] for key in payload if key != "objects"},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
