#!/usr/bin/env python3
"""Create-only Task 370 Raw S3 staging with immutable readback receipts."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import sha256_file, write_json_create_only  # noqa: E402


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_370_pedestrian_scale_transition_timeline_data-pipeline/"


def local_objects(raw_root: Path) -> list[dict[str, Any]]:
    paths = sorted(
        path
        for group in (raw_root / "videos", raw_root / "annotations")
        if group.is_dir()
        for path in group.rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    return [
        {
            "path": path,
            "key": path.relative_to(raw_root).as_posix(),
            "s3_key": PREFIX + path.relative_to(raw_root).as_posix(),
            "uri": f"s3://{BUCKET}/{PREFIX}{path.relative_to(raw_root).as_posix()}",
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]


def head(client: Any, row: dict[str, Any]) -> dict[str, Any] | None:
    try:
        observed = client.head_object(Bucket=BUCKET, Key=row["s3_key"])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    tags = client.get_object_tagging(
        Bucket=BUCKET, Key=row["s3_key"], VersionId=observed.get("VersionId")
    )
    owner = next((tag["Value"] for tag in tags.get("TagSet", []) if tag["Key"] == "Owner"), None)
    return {
        "key": row["key"],
        "uri": row["uri"],
        "size_bytes": int(observed["ContentLength"]),
        "sha256": observed.get("Metadata", {}).get("sha256"),
        "version_id": observed.get("VersionId"),
        "etag": str(observed.get("ETag", "")).strip('"'),
        "server_side_encryption": observed.get("ServerSideEncryption"),
        "owner_tag": owner,
    }


def verify_existing(row: dict[str, Any], observed: dict[str, Any]) -> None:
    if (observed["size_bytes"], observed["sha256"]) != (row["size_bytes"], row["sha256"]):
        raise ValueError(f"Raw S3 collision differs for {row['uri']}")
    if (
        not observed["version_id"] or not observed["etag"]
        or observed["server_side_encryption"] != "AES256"
        or observed["owner_tag"] != "task-owner"
    ):
        raise ValueError(f"Raw S3 controls differ for {row['uri']}")


def upload_one(row: dict[str, Any]) -> dict[str, Any]:
    client = boto3.client("s3")
    observed = head(client, row)
    if observed is not None:
        verify_existing(row, observed)
        return observed
    with row["path"].open("rb") as handle:
        try:
            client.put_object(
                Bucket=BUCKET,
                Key=row["s3_key"],
                Body=handle,
                ContentLength=row["size_bytes"],
                ServerSideEncryption="AES256",
                Tagging="Owner=task-owner",
                Metadata={"sha256": row["sha256"]},
                IfNoneMatch="*",
            )
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
                raise
    observed = head(client, row)
    if observed is None:
        raise ValueError(f"Raw S3 object is absent after upload: {row['uri']}")
    verify_existing(row, observed)
    return observed


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan or apply Task 370 Raw staging.")
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--expected-seq-count", required=True, type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if DEFAULT_CONFIG.raw_s3_prefix != f"s3://{BUCKET}/{PREFIX}":
            raise ValueError("Raw S3 destination differs from frozen Task 370 config")
        rows = local_objects(args.raw_root)
        if not rows:
            raise ValueError("Raw root contains no regular source objects")
        seq_count = sum(row["key"].endswith(".seq") for row in rows)
        vbb_count = sum(row["key"].endswith(".vbb") for row in rows)
        if (seq_count, vbb_count) != (args.expected_seq_count, DEFAULT_CONFIG.expected_source_videos):
            raise ValueError(
                f"source census differs: seq={seq_count}/{args.expected_seq_count}, "
                f"vbb={vbb_count}/{DEFAULT_CONFIG.expected_source_videos}"
            )
        client = boto3.client("s3")
        plans: list[dict[str, Any]] = []
        for row in rows:
            observed = head(client, row)
            if observed is None:
                plans.append({"key": row["key"], "uri": row["uri"], "action": "create"})
            else:
                verify_existing(row, observed)
                plans.append({"key": row["key"], "uri": row["uri"], "action": "reuse-identical"})
        if not args.apply:
            payload = {
                "schema_version": "task-370-raw-stage-plan/1",
                "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
                "object_count": len(rows),
                "total_bytes": sum(row["size_bytes"] for row in rows),
                "create_count": sum(item["action"] == "create" for item in plans),
                "reuse_count": sum(item["action"] == "reuse-identical" for item in plans),
                "objects": plans,
            }
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                observed_rows = list(executor.map(upload_one, rows))
            payload = {
                "schema_version": "task-370-raw-stage-receipt/1",
                "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
                "object_count": len(observed_rows),
                "total_bytes": sum(row["size_bytes"] for row in observed_rows),
                "objects": observed_rows,
            }
        write_json_create_only(args.output, payload)
    except (OSError, ValueError, ClientError) as exc:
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
