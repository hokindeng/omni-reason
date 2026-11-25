#!/usr/bin/env python3
"""Inventory and create-only mirror the Task 438 AV2 Raw subset."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    CAMERA_NAME,
    EXPECTED_SOURCE_LOGS,
    RAW_PREFIX,
    SOURCE_BUCKET,
    SOURCE_LOG_COUNTS,
    SOURCE_PREFIX,
    SOURCE_SPLITS,
)

CONTROL_SUFFIXES = {
    "annotations.feather",
    "city_SE3_egovehicle.feather",
    "calibration/egovehicle_SE3_sensor.feather",
    "calibration/intrinsics.feather",
}


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _discover_log_ids(client: object, split: str) -> list[str]:
    prefix = f"{SOURCE_PREFIX}/{split}/"
    pages = client.get_paginator("list_objects_v2").paginate(
        Bucket=SOURCE_BUCKET, Prefix=prefix, Delimiter="/"
    )
    ids = []
    for page in pages:
        for item in page.get("CommonPrefixes", []):
            ids.append(str(item["Prefix"])[len(prefix) :].rstrip("/"))
    return sorted(ids)


def _inventory_log(client: object, split: str, log_id: str) -> list[dict[str, object]]:
    base = f"{SOURCE_PREFIX}/{split}/{log_id}/"
    records: list[dict[str, object]] = []
    for suffix in sorted(CONTROL_SUFFIXES):
        key = base + suffix
        item = client.head_object(Bucket=SOURCE_BUCKET, Key=key)
        records.append(
            {
                "source_bucket": SOURCE_BUCKET,
                "source_key": key,
                "relative_key": f"av2/sensor/{split}/{log_id}/{suffix}",
                "size": int(item["ContentLength"]),
                "etag": str(item["ETag"]).strip('"'),
                "last_modified": item["LastModified"].isoformat(),
            }
        )
    camera_prefix = base + f"sensors/cameras/{CAMERA_NAME}/"
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=SOURCE_BUCKET, Prefix=camera_prefix
    ):
        for item in page.get("Contents", []):
            key = str(item["Key"])
            if not key.endswith(".jpg"):
                continue
            records.append(
                {
                    "source_bucket": SOURCE_BUCKET,
                    "source_key": key,
                    "relative_key": "av2/sensor/" + key[len(f"{SOURCE_PREFIX}/") :],
                    "size": int(item["Size"]),
                    "etag": str(item["ETag"]).strip('"'),
                    "last_modified": item["LastModified"].isoformat(),
                }
            )
    records.sort(key=lambda record: str(record["source_key"]))
    if len(records) < 304:
        raise ValueError(f"{split}/{log_id} has incomplete Task 438 source scope")
    return records


def build_inventory(output_dir: Path, max_workers: int = 32) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = output_dir / "upstream-inventory.jsonl"
    temporary = Path(
        tempfile.mkstemp(prefix="task438-inventory-", suffix=".jsonl", dir=output_dir)[
            1
        ]
    )
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    log_ids = {split: _discover_log_ids(client, split) for split in SOURCE_SPLITS}
    for split in SOURCE_SPLITS:
        if len(log_ids[split]) != SOURCE_LOG_COUNTS[split]:
            raise ValueError(
                f"{split} has {len(log_ids[split])} logs, expected {SOURCE_LOG_COUNTS[split]}"
            )
    count = 0
    byte_count = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for split in SOURCE_SPLITS:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    per_log_records = executor.map(
                        lambda log_id: _inventory_log(client, split, log_id),
                        log_ids[split],
                    )
                    frame_counts = []
                    for records in per_log_records:
                        frame_counts.append(len(records) - len(CONTROL_SUFFIXES))
                        for record in records:
                            handle.write(canonical_json(record) + "\n")
                            count += 1
                            byte_count += int(record["size"])
                    if min(frame_counts) < 300:
                        raise ValueError(
                            f"{split} contains a log with fewer than 300 front-center frames"
                        )
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        camera_frame_range: dict[str, dict[str, int]] = {}
        for split in SOURCE_SPLITS:
            counts = []
            with temporary.open("r", encoding="utf-8") as source:
                per_log: dict[str, int] = {}
                for line in source:
                    record = json.loads(line)
                    marker = f"av2/sensor/{split}/"
                    relative = str(record["relative_key"])
                    if relative.startswith(marker) and relative.endswith(".jpg"):
                        log_id = relative[len(marker) :].split("/", 1)[0]
                        per_log[log_id] = per_log.get(log_id, 0) + 1
                counts = list(per_log.values())
            camera_frame_range[split] = {"minimum": min(counts), "maximum": max(counts)}
        if sum(map(len, log_ids.values())) != EXPECTED_SOURCE_LOGS:
            raise ValueError("annotated source log total differs from 850")
        summary = {
            "schema": "task438-av2-raw-summary/1",
            "source_dataset": "Argoverse 2 Sensor Dataset",
            "source_uri": f"s3://{SOURCE_BUCKET}/{SOURCE_PREFIX}/",
            "source_scope": "complete train and val logs; front-center camera plus annotations, poses, and calibration",
            "raw_prefix": RAW_PREFIX,
            "upstream_inventory_sha256": digest,
            "upstream_object_count": count,
            "upstream_bytes": byte_count,
            "log_counts": SOURCE_LOG_COUNTS,
            "log_ids": log_ids,
            "camera_frame_count_range": camera_frame_range,
        }
        temporary.replace(inventory_path)
        (output_dir / "upstream-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("destination must be an s3:// URI")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/") + "/"


def load_records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def copy_records(
    inventory_path: Path,
    summary_path: Path,
    destination: str,
    max_workers: int,
    limit: int | None,
) -> dict[str, object]:
    records = load_records(inventory_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        hashlib.sha256(inventory_path.read_bytes()).hexdigest()
        != summary["upstream_inventory_sha256"]
    ):
        raise ValueError("inventory digest differs from summary")
    if len(records) != int(summary["upstream_object_count"]):
        raise ValueError("inventory record count differs from summary")
    selected = records[:limit] if limit is not None else records
    bucket, prefix = parse_prefix(destination)
    source_client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    destination_client = boto3.client("s3")

    def copy_one(record: dict[str, object]) -> str:
        key = prefix + str(record["relative_key"])
        expected_etag = str(record["etag"])
        try:
            existing = destination_client.head_object(
                Bucket=bucket, Key=key, ChecksumMode="ENABLED"
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {
                "404",
                "NoSuchKey",
                "NotFound",
            }:
                raise
        else:
            if (
                int(existing["ContentLength"]) != int(record["size"])
                or existing.get("Metadata", {}).get("source-etag") != expected_etag
                or not existing.get("ChecksumSHA256")
                or existing.get("ServerSideEncryption") != "AES256"
            ):
                raise ValueError(
                    f"existing Raw object is not the same validated copy: s3://{bucket}/{key}"
                )
            return "skipped"
        source = source_client.get_object(
            Bucket=str(record["source_bucket"]), Key=str(record["source_key"])
        )
        body = source["Body"].read()
        if len(body) != int(record["size"]):
            raise ValueError(
                f"source byte count changed: s3://{record['source_bucket']}/{record['source_key']}"
            )
        if (
            "-" not in expected_etag
            and hashlib.md5(body, usedforsecurity=False).hexdigest() != expected_etag
        ):
            raise ValueError(
                f"source ETag content check failed: s3://{record['source_bucket']}/{record['source_key']}"
            )
        response = destination_client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            IfNoneMatch="*",
            Metadata={"source-etag": expected_etag},
            ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode(
                "ascii"
            ),
            ServerSideEncryption="AES256",
        )
        if not response.get("VersionId") or not response.get("ChecksumSHA256"):
            raise ValueError(
                f"write lacks VersionId or SHA-256 checksum: s3://{bucket}/{key}"
            )
        return "copied"

    counts = {"copied": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for outcome in executor.map(copy_one, selected):
            counts[outcome] += 1

    if limit is None:
        client = boto3.client("s3")
        for local, name in (
            (inventory_path, "upstream-inventory.jsonl"),
            (summary_path, "upstream-summary.json"),
        ):
            body = local.read_bytes()
            key = prefix + "manifests/" + name
            try:
                client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=body,
                    IfNoneMatch="*",
                    ChecksumSHA256=base64.b64encode(
                        hashlib.sha256(body).digest()
                    ).decode("ascii"),
                    ServerSideEncryption="AES256",
                    ContentType="application/json",
                )
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") not in {
                    "PreconditionFailed",
                    "412",
                }:
                    raise
                existing = client.get_object(Bucket=bucket, Key=key)["Body"].read()
                if existing != body:
                    raise ValueError(
                        f"refusing to overwrite different manifest s3://{bucket}/{key}"
                    )
                counts["skipped"] += 1
            else:
                counts["copied"] += 1
    return {"schema": "task438-raw-copy-result/1", "selected": len(selected), **counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory = subparsers.add_parser("inventory")
    inventory.add_argument("--output-dir", type=Path, required=True)
    inventory.add_argument("--max-workers", type=int, default=32)
    copy = subparsers.add_parser("copy")
    copy.add_argument("--inventory", type=Path, required=True)
    copy.add_argument("--summary", type=Path, required=True)
    copy.add_argument("--destination", default=RAW_PREFIX)
    copy.add_argument("--max-workers", type=int, default=16)
    copy.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "inventory":
        result = build_inventory(args.output_dir, args.max_workers)
    else:
        result = copy_records(
            args.inventory, args.summary, args.destination, args.max_workers, args.limit
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
