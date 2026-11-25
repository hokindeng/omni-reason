"""Read-only exact-version staging from the authorized Task_712 S3 Raw prefix."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.config import BUCKET, RAW_PREFIX
from src.pipeline.raw_census import EXPECTED, digest, inventory_name, validate_inventory


def retain(s3, key, version, expected_sha, expected_bytes, output):
    if not key.startswith(RAW_PREFIX) or not version or version == "null":
        raise ValueError("Only version-bound Task_712 Raw objects may be staged")
    if output.exists() or output.is_symlink():
        if (
            output.is_symlink()
            or output.stat().st_size != expected_bytes
            or digest(output) != expected_sha
        ):
            raise ValueError("Existing Raw staging identity differs; no overwrite")
        return
    response = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)
    if (
        response.get("VersionId") != version
        or response["ContentLength"] != expected_bytes
    ):
        response["Body"].close()
        raise ValueError("S3 exact-version identity or byte count differs")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="raw-", dir=output.parent)
    temporary = Path(name)
    try:
        h = hashlib.sha256()
        size = 0
        with os.fdopen(fd, "wb") as f:
            for block in response["Body"].iter_chunks(chunk_size=8 * 1024 * 1024):
                h.update(block)
                size += len(block)
                f.write(block)
        if size != expected_bytes or h.hexdigest() != expected_sha:
            raise ValueError("Raw S3 bytes fail SHA-256")
        # Hard-link creation fails if another writer already created the destination.
        os.link(temporary, output)
    finally:
        response["Body"].close()
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-b", action="store_true")
    parser.add_argument("--inventory-version", required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name="us-east-2")
    key = RAW_PREFIX + "_provenance/" + inventory_name(args.gate_b)
    head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=args.inventory_version)
    if head["ContentLength"] > 1_000_000:
        raise ValueError("Raw inventory exceeds expected bounds")
    # Check completeness before staging the inventory or any archive bytes.
    body = s3.get_object(Bucket=BUCKET, Key=key, VersionId=args.inventory_version)[
        "Body"
    ]
    try:
        data = body.read()
    finally:
        body.close()
    if hashlib.sha256(data).hexdigest() != args.inventory_sha256:
        raise ValueError("Inventory SHA-256 differs")
    raw = json.loads(data)
    parts = validate_inventory(raw, args.gate_b)
    provenance = args.output_directory / "_provenance"
    retain(
        s3,
        key,
        args.inventory_version,
        args.inventory_sha256,
        len(data),
        provenance / inventory_name(args.gate_b),
    )
    for part in parts:
        if part["s3_key"] != RAW_PREFIX + "sRGB_training/" + part["name"]:
            raise ValueError("Archive key is outside the original release layout")
        retain(
            s3,
            part["s3_key"],
            part["version_id"],
            part["sha256"],
            part["bytes"],
            args.output_directory / "sRGB_training" / part["name"],
        )
    for name, sha in EXPECTED.items():
        key = RAW_PREFIX + "_provenance/" + name
        head = s3.head_object(Bucket=BUCKET, Key=key)
        retain(
            s3, key, head["VersionId"], sha, head["ContentLength"], provenance / name
        )
    print(
        json.dumps(
            {
                "staged_parts": len(parts),
                "scope": "gate-b" if args.gate_b else "full",
                "raw_inventory_sha256": args.inventory_sha256,
                "writes_to_s3": False,
            }
        )
    )


if __name__ == "__main__":
    main()
