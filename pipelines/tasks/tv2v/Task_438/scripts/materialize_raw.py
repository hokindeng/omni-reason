#!/usr/bin/env python3
"""Materialize and verify the frozen Raw inventory without local overwrites."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore import UNSIGNED
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_PREFIX  # noqa: E402

CONTROL_SUFFIXES = (
    "annotations.feather",
    "city_SE3_egovehicle.feather",
    "calibration/egovehicle_SE3_sensor.feather",
    "calibration/intrinsics.feather",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("source prefix must use s3://")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/") + "/"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--raw-prefix", default=RAW_PREFIX)
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-workers", type=int, default=32)
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be positive")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if _sha256(args.inventory) != summary["upstream_inventory_sha256"]:
        raise ValueError("upstream inventory SHA-256 differs from frozen summary")
    records = [
        json.loads(line)
        for line in args.inventory.read_text(encoding="utf-8").splitlines()
    ]
    if len(records) != int(summary["upstream_object_count"]):
        raise ValueError("upstream inventory count differs from frozen summary")
    if args.controls_only:
        records = [
            record
            for record in records
            if str(record["relative_key"]).endswith(CONTROL_SUFFIXES)
        ]
    if args.limit is not None:
        records = records[: args.limit]

    if args.upstream:
        client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        raw_bucket = raw_key_prefix = None
    else:
        client = boto3.client("s3")
        raw_bucket, raw_key_prefix = parse_prefix(args.raw_prefix)

    def materialize(record: dict[str, object]) -> str:
        relative_key = str(record["relative_key"])
        expected_size = int(record["size"])
        expected_source_etag = str(record["etag"])
        if args.upstream:
            bucket = str(record["source_bucket"])
            key = str(record["source_key"])
            head = client.head_object(Bucket=bucket, Key=key)
            expected_sha256 = None
        else:
            bucket = str(raw_bucket)
            key = str(raw_key_prefix) + relative_key
            head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            if (
                head.get("Metadata", {}).get("source-etag") != expected_source_etag
                or not head.get("ChecksumSHA256")
                or not head.get("VersionId")
                or head.get("ServerSideEncryption") != "AES256"
            ):
                raise ValueError(f"canonical Raw controls fail at s3://{bucket}/{key}")
            expected_sha256 = base64.b64decode(head["ChecksumSHA256"]).hex()
        if int(head["ContentLength"]) != expected_size:
            raise ValueError(f"source size mismatch at s3://{bucket}/{key}")

        destination = args.destination / relative_key
        if destination.exists():
            if not destination.is_file() or destination.stat().st_size != expected_size:
                raise ValueError(f"different local path already exists: {destination}")
            if expected_sha256:
                if _sha256(destination) != expected_sha256:
                    raise ValueError(f"local SHA-256 mismatch: {destination}")
            elif "-" not in expected_source_etag:
                digest = hashlib.md5(
                    destination.read_bytes(), usedforsecurity=False
                ).hexdigest()
                if digest != expected_source_etag:
                    raise ValueError(f"local upstream ETag mismatch: {destination}")
            return "skipped"

        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", dir=destination.parent
        )
        sha256 = hashlib.sha256()
        md5 = hashlib.md5(usedforsecurity=False)
        try:
            response = client.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            byte_count = 0
            with os.fdopen(descriptor, "wb") as handle:
                for block in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
                    handle.write(block)
                    byte_count += len(block)
                    sha256.update(block)
                    md5.update(block)
            if byte_count != expected_size:
                raise ValueError(f"downloaded size mismatch at s3://{bucket}/{key}")
            if expected_sha256 and sha256.hexdigest() != expected_sha256:
                raise ValueError(f"downloaded SHA-256 mismatch at s3://{bucket}/{key}")
            if (
                not expected_sha256
                and "-" not in expected_source_etag
                and md5.hexdigest() != expected_source_etag
            ):
                raise ValueError(
                    f"downloaded upstream ETag mismatch at s3://{bucket}/{key}"
                )
            try:
                os.link(temporary_name, destination)
            except FileExistsError as error:
                raise ValueError(
                    f"refusing to overwrite concurrently created {destination}"
                ) from error
        finally:
            temporary = Path(temporary_name)
            if temporary.exists():
                temporary.unlink()
        return "created"

    counts = {"created": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        for outcome in executor.map(materialize, records):
            counts[outcome] += 1
    print(
        json.dumps(
            {
                "schema": "task438-raw-materialization/1",
                "source": "upstream" if args.upstream else args.raw_prefix,
                "controls_only": args.controls_only,
                "selected_object_count": len(records),
                **counts,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
