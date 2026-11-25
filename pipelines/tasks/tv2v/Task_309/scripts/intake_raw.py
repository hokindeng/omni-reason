#!/usr/bin/env python3
"""Download publisher-linked VidOR archives and create exact versioned Raw objects."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


EXPECTED_ACCOUNT = "__OMNI_AWS_ACCOUNT__"
BUCKET = "__OMNI_TV2V_BUCKET__"
BUCKET_REGION = "us-east-2"
KEY_PREFIX = (
    "raw/taxonomy/Task_309_video_object_relation_annotation_data-pipeline/"
)
OWNER_TAGS = "Owner=task-owner&Task=Task_309&Stage=Raw"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def hash_file(path: Path) -> dict[str, Any]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
            size += len(block)
    return {
        "bytes": size,
        "sha256": sha256.hexdigest(),
        "sha256_base64": base64.b64encode(sha256.digest()).decode("ascii"),
        "md5": md5.hexdigest(),
        "md5_base64": base64.b64encode(md5.digest()).decode("ascii"),
    }


def write_atomic(path: Path, document: dict[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def stream_object_hash(body: Any) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    try:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    finally:
        body.close()
    return {"bytes": size, "sha256": digest.hexdigest()}


def current_version(s3: Any, key: str) -> dict[str, Any] | None:
    versions = s3.list_object_versions(Bucket=BUCKET, Prefix=key)
    exact = [item for item in versions.get("Versions", []) if item["Key"] == key]
    markers = [item for item in versions.get("DeleteMarkers", []) if item["Key"] == key]
    if markers:
        raise ValueError(f"Raw key has delete-marker history: {key}")
    if len(exact) > 1:
        raise ValueError(f"Raw create-once key has multiple object versions: {key}")
    current = [item for item in exact if item.get("IsLatest")]
    if not current:
        return None
    if len(current) != 1:
        raise ValueError(f"Raw key does not have one current version: {key}")
    return current[0]


def verify_existing(
    s3: Any,
    *,
    key: str,
    expected: dict[str, Any],
) -> dict[str, Any]:
    version = current_version(s3, key)
    if version is None:
        raise ValueError(f"Expected Raw object is missing: {key}")
    version_id = version["VersionId"]
    head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    tags = s3.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)
    observed_tags = {item["Key"]: item["Value"] for item in tags["TagSet"]}
    if head["ContentLength"] != expected["bytes"]:
        raise ValueError(f"Existing Raw byte count differs: {key}")
    if head.get("Metadata", {}).get("sha256") != expected["sha256"]:
        raise ValueError(f"Existing Raw SHA metadata differs: {key}")
    if head.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"Existing Raw encryption differs: {key}")
    if observed_tags != {"Owner": "task-owner", "Stage": "Raw", "Task": "Task_309"}:
        raise ValueError(f"Existing Raw tags differ: {key}")
    response = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    readback = stream_object_hash(response["Body"])
    if readback != {"bytes": expected["bytes"], "sha256": expected["sha256"]}:
        raise ValueError(f"Existing Raw full readback differs: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "is_latest": True,
        "bytes": head["ContentLength"],
        "etag": head["ETag"].strip('"'),
        "checksum_sha256": head.get("ChecksumSHA256"),
        "server_side_encryption": head.get("ServerSideEncryption"),
        "metadata_sha256": head.get("Metadata", {}).get("sha256"),
        "full_stream_readback_sha256": readback["sha256"],
        "full_stream_readback_status": "PASS",
        "tags": observed_tags,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-config", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--only", action="append")
    parser.add_argument("--remove-cache-after-verification", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    upstream = json.loads(args.upstream_config.read_text(encoding="utf-8"))
    revision = upstream["distribution"]["revision"]
    all_objects = upstream["included_objects"]
    objects = all_objects
    if args.only:
        selected_names = set(args.only)
        known_names = {item["name"] for item in objects}
        unknown = sorted(selected_names - known_names)
        if unknown:
            raise ValueError(f"Unknown upstream object selection: {unknown}")
        objects = [item for item in objects if item["name"] in selected_names]
    if not objects:
        raise ValueError("No upstream objects selected")

    session = boto3.Session(region_name=BUCKET_REGION)
    sts = session.client("sts", config=Config(retries={"max_attempts": 10, "mode": "standard"}))
    identity = sts.get_caller_identity()
    if identity["Account"] != EXPECTED_ACCOUNT:
        raise ValueError("AWS account differs from the frozen Task 309 destination")
    s3 = session.client(
        "s3",
        config=Config(
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    if s3.get_bucket_versioning(Bucket=BUCKET).get("Status") != "Enabled":
        raise ValueError("Raw bucket versioning is not enabled")
    prefix_inventory = s3.list_object_versions(Bucket=BUCKET, Prefix=KEY_PREFIX)
    known_keys = {KEY_PREFIX + item["name"] for item in upstream["included_objects"]}
    unexpected_versions = [
        item for item in prefix_inventory.get("Versions", []) if item["Key"] not in known_keys
    ]
    delete_markers = prefix_inventory.get("DeleteMarkers", [])
    uploads = s3.list_multipart_uploads(Bucket=BUCKET, Prefix=KEY_PREFIX).get("Uploads", [])
    if unexpected_versions or delete_markers or uploads:
        raise ValueError("Raw prefix has unexpected versions, delete markers, or multipart uploads")

    cache_root = args.cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "schema": "task309-raw-source-receipt/1",
        "observed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset": "VidOR",
        "selected_objects": [item["name"] for item in objects],
        "complete_inventory_object_count": len(all_objects),
        "scope_complete": len(objects) == len(all_objects),
        "publisher": {
            "page": upstream["publisher_page"],
            "distribution_repository": upstream["distribution"]["repository"],
            "revision": revision,
            "declared_license_tag": upstream["distribution"]["declared_license_tag"],
        },
        "aws": {
            "account": identity["Account"],
            "bucket": BUCKET,
            "region": BUCKET_REGION,
            "prefix": f"s3://{BUCKET}/{KEY_PREFIX}",
            "bucket_versioning": "Enabled",
        },
        "objects": [],
    }
    for item in objects:
        name = item["name"]
        key = KEY_PREFIX + name
        existing = current_version(s3, key)
        if existing is not None:
            verified = verify_existing(s3, key=key, expected=item)
            verified["status"] = "SKIPPED_EXACT"
            receipt["objects"].append(verified)
            write_atomic(args.receipt.resolve(), receipt)
            print(f"SKIPPED_EXACT\t{name}\t{verified['version_id']}", flush=True)
            continue
        path = cache_root / name
        cached = hash_file(path) if path.exists() else None
        if (
            cached is None
            or cached["bytes"] != item["bytes"]
            or cached["sha256"] != item["sha256"]
        ):
            if cached is not None and cached["bytes"] >= item["bytes"]:
                raise ValueError(
                    f"Cached object is complete-sized or oversized but differs; "
                    f"move it aside explicitly before retry: {path}"
                )
            url = (
                "https://huggingface.co/datasets/shangxd/vidor/resolve/"
                f"{revision}/{quote(name)}?download=true"
            )
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "8",
                    "--retry-delay",
                    "3",
                    "--continue-at",
                    "-",
                    "--output",
                    str(path),
                    url,
                ],
                check=True,
            )
        local = hash_file(path)
        if local["bytes"] != item["bytes"] or local["sha256"] != item["sha256"]:
            raise ValueError(f"Downloaded upstream object differs: {name}")
        try:
            with path.open("rb") as stream:
                response = s3.put_object(
                    Bucket=BUCKET,
                    Key=key,
                    Body=stream,
                    ContentLength=local["bytes"],
                    ContentMD5=local["md5_base64"],
                    ChecksumSHA256=local["sha256_base64"],
                    ServerSideEncryption="AES256",
                    Tagging=OWNER_TAGS,
                    Metadata={
                        "sha256": local["sha256"],
                        "upstream-revision": revision,
                    },
                    IfNoneMatch="*",
                )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 412:
                raise ValueError(f"Raw create-once race detected: {key}") from error
            raise
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"Raw upload returned no VersionId: {key}")
        verified = verify_existing(s3, key=key, expected=item)
        if verified["version_id"] != version_id:
            raise ValueError(f"Raw current VersionId drifted after upload: {key}")
        verified["status"] = "CREATED"
        receipt["objects"].append(verified)
        write_atomic(args.receipt.resolve(), receipt)
        print(f"CREATED\t{name}\t{version_id}", flush=True)
        if args.remove_cache_after_verification:
            path.unlink()

    receipt["object_count"] = len(receipt["objects"])
    receipt["total_bytes"] = sum(item["bytes"] for item in receipt["objects"])
    receipt["status"] = "PASS"
    receipt["receipt_sha256"] = hashlib.sha256(canonical_bytes(receipt)).hexdigest()
    write_atomic(args.receipt.resolve(), receipt)
    print(json.dumps({
        "status": "PASS",
        "object_count": receipt["object_count"],
        "total_bytes": receipt["total_bytes"],
        "receipt_sha256": receipt["receipt_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"ERROR: {error}")
        raise SystemExit(2) from None
