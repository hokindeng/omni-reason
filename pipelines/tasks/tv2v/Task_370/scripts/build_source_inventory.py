#!/usr/bin/env python3
"""Build a local-prestage or immutable-S3 Task 370 source inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import canonical_sha256, sha256_file, write_json_create_only  # noqa: E402


def local_rows(raw_root: Path) -> list[dict[str, Any]]:
    paths = sorted(
        path
        for group in (raw_root / "videos", raw_root / "annotations")
        if group.is_dir()
        for path in group.rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    if not paths:
        raise ValueError("Raw root contains no regular SEQ/VBB source objects")
    return [
        {
            "key": path.relative_to(raw_root).as_posix(),
            "uri": f"{DEFAULT_CONFIG.raw_s3_prefix}{path.relative_to(raw_root).as_posix()}",
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "version_id": None,
            "etag": None,
            "server_side_encryption": None,
            "owner_tag": None,
        }
        for path in paths
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Task 370 source inventory.")
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--expected-seq-count", required=True, type=int)
    parser.add_argument("--s3-head-receipt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        rows = local_rows(args.raw_root)
        seq_count = sum(row["key"].endswith(".seq") for row in rows)
        vbb_count = sum(row["key"].endswith(".vbb") for row in rows)
        if (seq_count, vbb_count) != (args.expected_seq_count, DEFAULT_CONFIG.expected_source_videos):
            raise ValueError(
                f"source census differs: seq={seq_count}/{args.expected_seq_count}, "
                f"vbb={vbb_count}/{DEFAULT_CONFIG.expected_source_videos}"
            )
        state = "local-prestage"
        if args.s3_head_receipt is not None:
            receipt = json.loads(args.s3_head_receipt.read_text(encoding="utf-8"))
            if receipt.get("schema_version") != "task-370-raw-stage-receipt/1":
                raise ValueError("S3 head receipt schema differs")
            remote = {row["key"]: row for row in receipt.get("objects", [])}
            if set(remote) != {row["key"] for row in rows}:
                raise ValueError("S3 head receipt key set differs from local source")
            for row in rows:
                observed = remote[row["key"]]
                if (row["size_bytes"], row["sha256"], row["uri"]) != (
                    observed.get("size_bytes"), observed.get("sha256"), observed.get("uri")
                ):
                    raise ValueError(f"S3 head receipt identity differs for {row['key']}")
                for field in ("version_id", "etag", "server_side_encryption", "owner_tag"):
                    row[field] = observed.get(field)
                if (
                    not row["version_id"] or not row["etag"]
                    or row["server_side_encryption"] != "AES256"
                    or row["owner_tag"] != "task-owner"
                ):
                    raise ValueError(f"S3 controls differ for {row['key']}")
            state = "immutable-s3"
        payload: dict[str, Any] = {
            "schema_version": "task-370-source-inventory/1",
            "task": {"id": DEFAULT_CONFIG.task_id, "name": DEFAULT_CONFIG.task_name},
            "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
            "state": state,
            "object_count": len(rows),
            "total_bytes": sum(row["size_bytes"] for row in rows),
            "objects": rows,
        }
        payload["source_inventory_sha256"] = canonical_sha256(payload)
        write_json_create_only(args.output, payload)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "state": payload["state"],
                "object_count": payload["object_count"],
                "total_bytes": payload["total_bytes"],
                "source_inventory_sha256": payload["source_inventory_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
