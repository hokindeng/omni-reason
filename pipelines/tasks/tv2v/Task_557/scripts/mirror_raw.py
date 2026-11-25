#!/usr/bin/env python3
"""Mirror the locked MoCA archive and license to encrypted, versioned S3 Raw."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    ARCHIVE_BYTES,
    ARCHIVE_ETAG,
    ARCHIVE_NAME,
    ARCHIVE_URL,
    LICENSE_BYTES,
    LICENSE_NAME,
    LICENSE_URL,
    RAW_PREFIX,
    TASK_ID,
)
from src.pipeline.inventory import canonical_sha256, sha256_file  # noqa: E402

ARTIFACTS = (
    (ARCHIVE_NAME, ARCHIVE_URL, ARCHIVE_BYTES, ARCHIVE_ETAG),
    (LICENSE_NAME, LICENSE_URL, LICENSE_BYTES, None),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--retain-local", action="store_true")
    return parser.parse_args()


def download(url: str, destination: Path, expected_bytes: int) -> None:
    if destination.is_file() and destination.stat().st_size == expected_bytes:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "Task557-Raw/0.1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=300) as response, partial.open("ab" if offset else "xb") as out:
        if offset and response.status != 206:
            raise ValueError("publisher endpoint did not honor resumable Range request")
        for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
            out.write(block)
    if partial.stat().st_size != expected_bytes:
        raise ValueError("publisher byte count differs from locked HEAD response")
    partial.replace(destination)


def verify_existing(s3: object, bucket: str, key: str, size: int, digest: str) -> dict[str, str] | None:
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    if int(head["ContentLength"]) != size or head.get("Metadata", {}).get("sha256") != digest:
        raise FileExistsError(f"different Raw bytes already exist at s3://{bucket}/{key}")
    if head.get("ServerSideEncryption") != "AES256" or not head.get("VersionId"):
        raise ValueError("Raw object lacks AES256 encryption or version identity")
    return {"version_id": head["VersionId"], "etag": head["ETag"].strip('"')}


def main() -> None:
    args = parse_args()
    if args.manifest.exists():
        raise FileExistsError(f"refusing to overwrite {args.manifest}")
    bucket, key_root = RAW_PREFIX.removeprefix("s3://").split("/", 1)
    s3 = boto3.Session(profile_name=args.profile, region_name=args.region).client("s3")
    objects = []
    for name, url, size, upstream_etag in ARTIFACTS:
        local = args.work_dir / name
        download(url, local, size)
        digest = sha256_file(local)
        key = f"{key_root}{name}"
        identity = verify_existing(s3, bucket, key, size, digest)
        if identity is None:
            s3.upload_file(
                str(local),
                bucket,
                key,
                ExtraArgs={
                    "ServerSideEncryption": "AES256",
                    "Tagging": f"Owner=task-owner&Task={TASK_ID}&Stage=Raw&Purpose=publisher-artifact",
                    "Metadata": {"sha256": digest, "source-url": url},
                },
            )
            identity = verify_existing(s3, bucket, key, size, digest)
            if identity is None:
                raise AssertionError("uploaded Raw object vanished")
        objects.append(
            {
                "relative_path": name,
                "bytes": size,
                "sha256": digest,
                "source_url": url,
                "upstream_etag": upstream_etag,
                "s3_uri": f"s3://{bucket}/{key}",
                **identity,
            }
        )
        if not args.retain_local:
            local.unlink()
    manifest = {
        "schema_version": "task557-moca-raw-manifest/1",
        "raw_prefix": RAW_PREFIX,
        "object_count": len(objects),
        "total_bytes": sum(row["bytes"] for row in objects),
        "objects": objects,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: manifest[key] for key in ("object_count", "total_bytes", "manifest_sha256")}))


if __name__ == "__main__":
    main()
