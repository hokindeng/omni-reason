#!/usr/bin/env python3
"""Stage immutable Task 619 Raw S3 objects onto a trusted worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(PIPELINE_ROOT))
from src.pipeline.config import RAW_PREFIX, REGION, SOURCE_OBJECTS, SPLITS, TASK_ID  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--region", default=REGION)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(f"refusing to overwrite {args.receipt}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    client = boto3.client("s3", region_name=args.region)
    bucket, prefix = RAW_PREFIX[5:].split("/", 1)
    records = []
    for split in SPLITS:
        expected = SOURCE_OBJECTS[split]
        destination = args.output_root / str(expected["filename"])
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        key = prefix + str(expected["filename"])
        temporary_handle = tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}-", dir=args.output_root, delete=False
        )
        temporary = Path(temporary_handle.name)
        temporary_handle.close()
        try:
            client.download_file(
                bucket,
                key,
                str(temporary),
                ExtraArgs={"VersionId": str(expected["version_id"])},
            )
            observed_sha = sha256_file(temporary)
            if temporary.stat().st_size != int(expected["size_bytes"]) or observed_sha != expected["sha256"]:
                raise ValueError(f"versioned Raw readback mismatch for {split}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        records.append(
            {
                "split": split,
                "filename": expected["filename"],
                "s3_uri": RAW_PREFIX + str(expected["filename"]),
                "version_id": expected["version_id"],
                "etag": expected["etag"],
                "size_bytes": expected["size_bytes"],
                "sha256": expected["sha256"],
            }
        )
        print(f"VERIFIED {split} {observed_sha}", flush=True)
    receipt = {
        "schema": "task619-raw-stage/1",
        "task_id": TASK_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "objects": records,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
