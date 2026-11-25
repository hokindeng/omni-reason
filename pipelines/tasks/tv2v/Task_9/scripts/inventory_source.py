#!/usr/bin/env python3
"""Record the exact six versioned source archives used by Task 9 v5."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import boto3

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import config as defaults

SOURCE_ARCHIVES = (
    "REDS/val_blur.zip",
    "REDS/val_sharp.zip",
    "REDS/train_blur.zip",
    "REDS/train_sharp.zip",
    "vimeo90k/vimeo_denoising_test.zip",
    "vimeo90k/vimeo_test_clean.zip",
)


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--region", default=defaults.REGION)
    parser.add_argument("--raw-prefix", default=defaults.RAW_S3_URI)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite source inventory: {args.output}")

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    client = session.client("s3", region_name=args.region)
    bucket, prefix = parse_s3(args.raw_prefix)
    if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise RuntimeError(f"Bucket versioning is not enabled: {bucket}")

    objects = []
    for relative in SOURCE_ARCHIVES:
        key = f"{prefix.rstrip('/')}/{relative}"
        observed = client.head_object(
            Bucket=bucket,
            Key=key,
            ChecksumMode="ENABLED",
        )
        version_id = observed.get("VersionId")
        if not isinstance(version_id, str) or not version_id:
            raise RuntimeError(f"Source object lacks VersionId: s3://{bucket}/{key}")
        checksums = {
            name: observed[name]
            for name in (
                "ChecksumCRC32",
                "ChecksumCRC32C",
                "ChecksumSHA1",
                "ChecksumSHA256",
                "ChecksumCRC64NVME",
            )
            if observed.get(name)
        }
        if not checksums:
            raise RuntimeError(f"Source object lacks an S3 checksum: s3://{bucket}/{key}")
        objects.append(
            {
                "uri": f"s3://{bucket}/{key}",
                "version_id": version_id,
                "bytes": int(observed["ContentLength"]),
                "etag": str(observed["ETag"]).strip('"'),
                "checksums": checksums,
                "last_modified_utc": observed["LastModified"].isoformat(),
            }
        )

    inventory = {
        "schema_version": "task9-v5-source-inventory/1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": defaults.TASK_SLUG,
        "raw_prefix": args.raw_prefix.rstrip("/") + "/",
        "bucket_versioning": "Enabled",
        "source_order": [
            "REDS validation",
            "REDS train",
            "Vimeo-90K test",
        ],
        "object_count": len(objects),
        "total_bytes": sum(item["bytes"] for item in objects),
        "objects": objects,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output),
                "sha256": digest,
                "object_count": inventory["object_count"],
                "total_bytes": inventory["total_bytes"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
