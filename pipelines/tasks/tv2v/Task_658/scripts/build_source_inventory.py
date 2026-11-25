#!/usr/bin/env python3
"""Seal Task 658's exact six-shard local or immutable-S3 source inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_CONFIG, SOURCE_SHARDS
from src.pipeline.source import PipelineError, canonical_sha256, sha256_file, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--s3-head-receipt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        root = args.raw_root.resolve()
        local = []
        for spec in SOURCE_SHARDS:
            path = root / spec.name
            if not path.is_file() or path.is_symlink():
                raise PipelineError(
                    f"required Raw shard is missing or unsafe: {spec.name}"
                )
            size = path.stat().st_size
            digest = sha256_file(path)
            if size != spec.size_bytes or digest != spec.sha256:
                raise PipelineError(f"official SA-V shard identity differs: {spec.name}")
            local.append(
                {"key": spec.name, "size_bytes": size, "sha256": digest}
            )

        receipt_by_key = {}
        state = "local-prestage"
        if args.s3_head_receipt is not None:
            receipt = json.loads(
                args.s3_head_receipt.read_text(encoding="utf-8")
            )
            rows = receipt.get("objects")
            if (
                receipt.get("schema_version") != "task-658-s3-head-receipt/1"
                or receipt.get("raw_s3_prefix") != DEFAULT_CONFIG.raw_s3_prefix
                or receipt.get("object_count") != len(SOURCE_SHARDS)
                or not isinstance(rows, list)
                or [row.get("key") for row in rows]
                != [item.name for item in SOURCE_SHARDS]
            ):
                raise PipelineError("S3 HEAD receipt contract differs")
            receipt_by_key = {row["key"]: row for row in rows}
            state = "immutable-s3"

        objects = []
        for row in local:
            remote = receipt_by_key.get(row["key"])
            if remote is not None and (
                remote.get("size_bytes") != row["size_bytes"]
                or remote.get("sha256") != row["sha256"]
                or not remote.get("version_id")
                or not remote.get("etag")
                or remote.get("server_side_encryption") != "AES256"
                or remote.get("owner_tag") != "human-reviewer"
            ):
                raise PipelineError(
                    f"S3 identity differs from local source: {row['key']}"
                )
            objects.append(
                {
                    **row,
                    "version_id": remote.get("version_id") if remote else None,
                    "etag": remote.get("etag") if remote else None,
                    "checksum_sha256": remote.get("checksum_sha256")
                    if remote
                    else None,
                    "server_side_encryption": remote.get(
                        "server_side_encryption"
                    )
                    if remote
                    else None,
                    "owner_tag": remote.get("owner_tag") if remote else None,
                }
            )

        payload = {
            "schema_version": "task-658-source-inventory/1",
            "state": state,
            "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
            "object_count": len(objects),
            "total_bytes": sum(row["size_bytes"] for row in objects),
            "objects": objects,
        }
        payload["source_inventory_sha256"] = canonical_sha256(payload)
        write_json(args.output, payload)
        print(
            json.dumps(
                {key: value for key, value in payload.items() if key != "objects"},
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
