#!/usr/bin/env python3
"""Freeze the completed strict Raw screen without downloading video payload.

Run this script on a Task-owned EC2 worker only after the quality service has
reached terminal success. It lists object metadata and downloads only each
small `quality.json` commit marker by its current VersionId. It performs no S3
writes and never materializes Input or Target video bytes.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.config import (  # noqa: E402
    ACCEPTED_KEY_PREFIX,
    SOURCE_REVISION,
    TASK_ID,
    canonical_sample_id,
)
from pipeline.raw_contract import canonical_source_order, validate_quality_record  # noqa: E402
from pipeline.reference_contract import resolve_embodiment  # noqa: E402

EXPECTED_FILES = {
    "input_video.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "quality.json": "application/json",
}


class InventoryError(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def require_current_identity(client: Any, bucket: str, key: str) -> dict[str, Any]:
    response = client.head_object(
        Bucket=bucket,
        Key=key,
        ChecksumMode="ENABLED",
    )
    metadata = response.get("Metadata") or {}
    version_id = response.get("VersionId")
    sha256 = metadata.get("sha256")
    if not isinstance(version_id, str) or not version_id:
        raise InventoryError(f"object has no VersionId: {key}")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise InventoryError(f"object has no declared SHA-256: {key}")
    if response.get("ServerSideEncryption") != "AES256":
        raise InventoryError(f"object is not SSE-S3 encrypted: {key}")
    checksum = response.get("ChecksumSHA256")
    if checksum != base64.b64encode(bytes.fromhex(sha256)).decode("ascii"):
        raise InventoryError(f"object checksum differs from declared SHA-256: {key}")
    return {
        "bucket": bucket,
        "key": key,
        "version_id": version_id,
        "bytes": int(response["ContentLength"]),
        "sha256": sha256,
        "checksum_sha256_base64": checksum,
        "content_type": response.get("ContentType"),
        "etag": str(response.get("ETag", "")).strip('"'),
        "server_side_encryption": response.get("ServerSideEncryption"),
        "metadata": metadata,
    }


def read_quality_marker(
    client: Any, bucket: str, identity: dict[str, Any]
) -> dict[str, Any]:
    response = client.get_object(
        Bucket=bucket,
        Key=identity["key"],
        VersionId=identity["version_id"],
        ChecksumMode="ENABLED",
    )
    body = response["Body"].read()
    if len(body) != identity["bytes"] or sha256_bytes(body) != identity["sha256"]:
        raise InventoryError(f"quality marker readback differs: {identity['key']}")
    return validate_quality_record(json.loads(body))


def list_groups(client: Any, bucket: str, prefix: str) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = str(item["Key"])
            relative = key.removeprefix(prefix)
            parts = PurePosixPath(relative).parts
            if len(parts) != 3:
                raise InventoryError(f"unexpected accepted key shape: {key}")
            scope, raw_sample_id, filename = parts
            groups.setdefault(f"{scope}/{raw_sample_id}", set()).add(filename)
    if not groups:
        raise InventoryError("accepted Raw prefix is empty")
    return groups


def build_inventory(client: Any, bucket: str, prefix: str) -> dict[str, Any]:
    groups = list_groups(client, bucket, prefix)
    candidates: list[dict[str, Any]] = []
    for group, observed in sorted(groups.items()):
        if observed != set(EXPECTED_FILES):
            raise InventoryError(
                f"accepted package must contain exactly four files: {group}: {sorted(observed)}"
            )
        scope, raw_sample_id = group.split("/", 1)
        objects: dict[str, dict[str, Any]] = {}
        for filename, expected_type in EXPECTED_FILES.items():
            identity = require_current_identity(
                client, bucket, f"{prefix}{group}/{filename}"
            )
            if identity["content_type"] != expected_type:
                raise InventoryError(
                    f"content type differs: {identity['key']}: {identity['content_type']}"
                )
            objects[filename] = identity
        quality = read_quality_marker(client, bucket, objects["quality.json"])
        if quality["sample_id"] != raw_sample_id or quality["replacement_scope"] != scope:
            raise InventoryError(f"quality marker identity differs from key: {group}")
        embodiment = resolve_embodiment(
            scope,
            quality["target_name"],
            source_path=quality["source_path"],
        )
        candidates.append(
            {
                "raw_sample_id": raw_sample_id,
                "replacement_scope": scope,
                "embodiment_id": embodiment["id"],
                "canonical_render_path": embodiment["canonical_render_path"],
                "source_order": list(canonical_source_order(quality, embodiment["id"])),
                "quality": quality,
                "objects": objects,
            }
        )
    candidates.sort(key=lambda item: tuple(item["source_order"]))
    for ordinal, candidate in enumerate(candidates):
        candidate["ordinal"] = ordinal
        candidate["sample_id"] = canonical_sample_id(ordinal)
    inventory = {
        "schema_version": "task320-accepted-raw-inventory/1",
        "task": TASK_ID,
        "source_revision": SOURCE_REVISION,
        "bucket": bucket,
        "prefix": prefix,
        "sample_count": len(candidates),
        "core_raw_object_count": len(candidates) * len(EXPECTED_FILES),
        "generated_at_utc": utc_now(),
        "samples": candidates,
    }
    inventory["inventory_sha256"] = sha256_bytes(canonical_json(inventory))
    return inventory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", default=ACCEPTED_KEY_PREFIX)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {args.output}")
    import boto3

    inventory = build_inventory(
        boto3.client("s3", region_name=args.region), args.bucket, args.prefix
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(inventory, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "sample_count": inventory["sample_count"],
                "object_count": inventory["core_raw_object_count"],
                "inventory_sha256": inventory["inventory_sha256"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
