#!/usr/bin/env python3
"""Create-only mirror of the pinned Task 376 source arrays into canonical Raw S3."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    COASTLINE_SHA256,
    COASTLINE_SOURCE_URL,
    RAW_PREFIX,
    RAW_STORE_BASENAME,
    RAW_STORE_URI,
    TASK_ID,
    UPSTREAM_LICENSE_SHA256,
    UPSTREAM_LICENSE_URL,
)

GCS_BUCKET = "weatherbench2"
GCS_STORE_PREFIX = (
    "datasets/era5/"
    "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr/"
)
ARRAYS = {"geopotential", "2m_temperature", "time", "level", "longitude", "latitude"}


@dataclass(frozen=True)
class SourceObject:
    source_uri: str
    download_url: str
    relative_path: str
    size: int
    generation: str
    etag: str
    md5_base64: str | None
    expected_sha256: str | None = None


def _http_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def list_gcs_objects() -> list[SourceObject]:
    base = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"
    selected: list[SourceObject] = []
    # List only the required roots. Listing the whole ERA5 store would walk all
    # unrelated variables and is both slower and less auditable.
    source_prefixes = [f"{GCS_STORE_PREFIX}.z"] + [
        f"{GCS_STORE_PREFIX}{name}/" for name in sorted(ARRAYS)
    ]
    for source_prefix in source_prefixes:
        token: str | None = None
        while True:
            query = {"prefix": source_prefix, "maxResults": "1000"}
            if token:
                query["pageToken"] = token
            payload = _http_json(base + "?" + urllib.parse.urlencode(query))
            for item in payload.get("items", []):
                name = item["name"]
                relative = name[len(GCS_STORE_PREFIX) :]
                encoded = urllib.parse.quote(name, safe="")
                generation = str(item["generation"])
                selected.append(
                    SourceObject(
                        source_uri=f"gs://{GCS_BUCKET}/{name}#{generation}",
                        download_url=(
                            f"https://storage.googleapis.com/download/storage/v1/b/"
                            f"{GCS_BUCKET}/o/{encoded}?alt=media&generation={generation}"
                        ),
                        relative_path=f"{RAW_STORE_BASENAME}/{relative}",
                        size=int(item["size"]),
                        generation=generation,
                        etag=str(item.get("etag", "")),
                        md5_base64=item.get("md5Hash"),
                    )
                )
            token = payload.get("nextPageToken")
            if not token:
                break
    selected.extend(
        [
            SourceObject(
                source_uri=UPSTREAM_LICENSE_URL,
                download_url=UPSTREAM_LICENSE_URL,
                relative_path=f"{RAW_STORE_BASENAME}/LICENSE",
                size=-1,
                generation="http-pinned",
                etag="",
                md5_base64=None,
                expected_sha256=UPSTREAM_LICENSE_SHA256,
            ),
            SourceObject(
                source_uri=COASTLINE_SOURCE_URL,
                download_url=COASTLINE_SOURCE_URL,
                relative_path=(
                    f"{RAW_STORE_BASENAME}/assets/ne_110m_coastline.geojson"
                ),
                size=-1,
                generation="natural-earth-v5.1.2",
                etag="",
                md5_base64=None,
                expected_sha256=COASTLINE_SHA256,
            ),
        ]
    )
    selected.sort(key=lambda item: item.relative_path)
    if len({item.relative_path for item in selected}) != len(selected):
        raise ValueError("duplicate Raw destination path")
    return selected


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _head(client, bucket: str, key: str):
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _download(source: SourceObject, destination: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with urllib.request.urlopen(source.download_url, timeout=300) as response, destination.open(
        "wb"
    ) as stream:
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            stream.write(chunk)
            digest.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    if source.size >= 0 and size != source.size:
        raise ValueError(f"source size mismatch: {source.relative_path}")
    if source.md5_base64 and base64.b64encode(md5.digest()).decode("ascii") != source.md5_base64:
        raise ValueError(f"source MD5 mismatch: {source.relative_path}")
    sha256 = digest.hexdigest()
    if source.expected_sha256 and sha256 != source.expected_sha256:
        raise ValueError(f"pinned SHA-256 mismatch: {source.relative_path}")
    return sha256, size


def ingest_one(client, bucket: str, prefix: str, source: SourceObject, temp_root: Path) -> dict:
    key = f"{prefix}/{source.relative_path}"
    existing = _head(client, bucket, key)
    if existing is not None:
        metadata = existing.get("Metadata", {})
        if (
            metadata.get("source-generation") != source.generation
            or not metadata.get("sha256")
            or (source.size >= 0 and int(existing["ContentLength"]) != source.size)
        ):
            raise ValueError(f"existing Raw object is not the exact pinned source: s3://{bucket}/{key}")
        return {
            "source_uri": source.source_uri,
            "source_generation": source.generation,
            "source_etag": source.etag,
            "destination_uri": f"s3://{bucket}/{key}",
            "destination_key": key,
            "destination_version_id": existing.get("VersionId"),
            "destination_etag": str(existing.get("ETag", "")).strip('"'),
            "size": int(existing["ContentLength"]),
            "sha256": metadata["sha256"],
            "status": "verified-existing",
        }
    safe_name = hashlib.sha256(source.relative_path.encode("utf-8")).hexdigest()
    temporary = temp_root / safe_name
    sha256, size = _download(source, temporary)
    metadata = {
        "source-generation": source.generation,
        "source-etag": source.etag[:1024],
        "sha256": sha256,
        "source-uri-sha256": hashlib.sha256(source.source_uri.encode("utf-8")).hexdigest(),
    }
    try:
        with temporary.open("rb") as stream:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                ContentLength=size,
                IfNoneMatch="*",
                ServerSideEncryption="AES256",
                Metadata=metadata,
                Tagging="Owner=task-owner&Task=Task_376",
                ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode("ascii"),
            )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {
            "PreconditionFailed",
            "ConditionalRequestConflict",
        }:
            raise
        existing = _head(client, bucket, key)
        if existing is None or existing.get("Metadata", {}).get("sha256") != sha256:
            raise
        response = existing
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "source_uri": source.source_uri,
        "source_generation": source.generation,
        "source_etag": source.etag,
        "destination_uri": f"s3://{bucket}/{key}",
        "destination_key": key,
        "destination_version_id": response.get("VersionId"),
        "destination_etag": str(response.get("ETag", "")).strip('"'),
        "size": size,
        "sha256": sha256,
        "status": "created",
    }


def _put_record(client, bucket: str, key: str, payload: bytes) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    existing = _head(client, bucket, key)
    if existing is not None:
        if existing.get("Metadata", {}).get("sha256") != digest:
            raise ValueError(f"record collision: s3://{bucket}/{key}")
        return {"version_id": existing.get("VersionId"), "sha256": digest}
    response = client.put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        ContentLength=len(payload),
        IfNoneMatch="*",
        ServerSideEncryption="AES256",
        Metadata={"sha256": digest},
        Tagging="Owner=task-owner&Task=Task_376",
        ContentType="application/json",
        ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
    )
    return {"version_id": response.get("VersionId"), "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination-prefix", default=RAW_PREFIX)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("--workers must be between 1 and 64")
    sources = list_gcs_objects()
    plan = {
        "schema": "task376-raw-plan/1",
        "task_id": TASK_ID,
        "destination_prefix": args.destination_prefix,
        "source_object_count": len(sources),
        "source_known_bytes": sum(max(item.size, 0) for item in sources),
        "array_roots": sorted(ARRAYS),
        "store_uri": RAW_STORE_URI,
    }
    if args.plan_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        print(json.dumps(plan, indent=2, sort_keys=True))
        return
    bucket, prefix = parse_s3(args.destination_prefix)
    client = boto3.client(
        "s3",
        config=Config(max_pool_connections=64, retries={"max_attempts": 10, "mode": "adaptive"}),
    )
    with tempfile.TemporaryDirectory(prefix="task376-raw-") as name:
        temp_root = Path(name)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            rows = list(
                executor.map(
                    lambda source: ingest_one(client, bucket, prefix, source, temp_root),
                    sources,
                )
            )
    rows.sort(key=lambda row: row["destination_key"])
    inventory_payload = b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )
    inventory_sha256 = hashlib.sha256(inventory_payload).hexdigest()
    inventory_key = f"{prefix}/_inventory/raw_inventory-{inventory_sha256}.jsonl"
    inventory_record = _put_record(client, bucket, inventory_key, inventory_payload)
    summary = {
        **plan,
        "schema": "task376-raw-inventory-summary/1",
        "inventory_sha256": inventory_sha256,
        "inventory_uri": f"s3://{bucket}/{inventory_key}",
        "inventory_version_id": inventory_record["version_id"],
        "object_count": len(rows),
        "byte_count": sum(row["size"] for row in rows),
        "created_count": sum(row["status"] == "created" for row in rows),
        "verified_existing_count": sum(row["status"] == "verified-existing" for row in rows),
    }
    summary_payload = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    summary_key = f"{prefix}/_inventory/raw_summary-{inventory_sha256}.json"
    _put_record(client, bucket, summary_key, summary_payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(summary_payload)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
