#!/usr/bin/env python3
"""Mirror the exact canonical LeHome subset to versioned, encrypted S3 Raw."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import ssl
import sys
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

import boto3
from botocore.exceptions import ClientError
import certifi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    DATASET,
    DATASET_REVISION,
    DATASET_SUBSET,
    RAW_PREFIX,
    TASK_ID,
)
from src.pipeline.inventory import canonical_sha256, sha256_file  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--retain-local",
        action="store_true",
        help="Keep mirrored bytes for inventory and generation on the same worker.",
    )
    return parser.parse_args()


def _json(url: str) -> Any:
    request = Request(url, headers={"User-Agent": "Task421-Raw/0.1.0"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(request, timeout=120, context=context) as response:
        return json.load(response)


def list_files() -> list[dict[str, Any]]:
    endpoint = (
        f"https://huggingface.co/api/datasets/{DATASET}/tree/"
        f"{DATASET_REVISION}/{DATASET_SUBSET}?recursive=true&limit=1000"
    )
    rows = [row for row in _json(endpoint) if row.get("type") == "file"]
    if not rows:
        raise ValueError("Hugging Face returned no canonical subset files")
    paths = [str(row["path"]) for row in rows]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate upstream paths")
    required = {
        f"{DATASET_SUBSET}/meta/info.json",
        f"{DATASET_SUBSET}/meta/episodes/chunk-000/file-000.parquet",
    }
    if not required.issubset(paths):
        raise ValueError("canonical metadata files are missing")
    return sorted(rows, key=lambda row: row["path"])


def download(url: str, destination: Path, expected_size: int) -> None:
    if destination.is_file() and destination.stat().st_size == expected_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    request = Request(url, headers={"User-Agent": "Task421-Raw/0.1.0"})
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(request, timeout=300, context=context) as response, partial.open("xb") as out:
        while block := response.read(8 * 1024 * 1024):
            out.write(block)
    if partial.stat().st_size != expected_size:
        partial.unlink()
        raise ValueError(f"upstream size mismatch for {url}")
    partial.replace(destination)


def verify_existing(s3: Any, bucket: str, key: str, size: int, digest: str) -> dict[str, Any] | None:
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    if int(head["ContentLength"]) != size or head.get("Metadata", {}).get("sha256") != digest:
        raise FileExistsError(f"different Raw bytes already exist at s3://{bucket}/{key}")
    if head.get("ServerSideEncryption") != "AES256" or not head.get("VersionId"):
        raise ValueError(f"Raw object lacks AES256/version identity: s3://{bucket}/{key}")
    return {"version_id": head["VersionId"], "etag": head["ETag"].strip('"')}


def process(
    row: dict[str, Any],
    work_dir: Path,
    s3: Any,
    bucket: str,
    key_root: str,
    retain_local: bool,
) -> dict[str, Any]:
    upstream_path = str(row["path"])
    relative = upstream_path.removeprefix(f"{DATASET_SUBSET}/")
    size = int(row["size"])
    local = work_dir / upstream_path
    url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/"
        f"{quote(upstream_path, safe='/')}"
    )
    download(url, local, size)
    digest = sha256_file(local)
    key = f"{key_root}{relative}"
    existing = verify_existing(s3, bucket, key, size, digest)
    if existing is None:
        s3.upload_file(
            str(local),
            bucket,
            key,
            ExtraArgs={
                "ServerSideEncryption": "AES256",
                "Tagging": f"Owner=task-owner&Task={TASK_ID}",
                "Metadata": {
                    "sha256": digest,
                    "upstream-revision": DATASET_REVISION,
                },
            },
        )
        existing = verify_existing(s3, bucket, key, size, digest)
        if existing is None:
            raise AssertionError("uploaded Raw object vanished")
    if not retain_local:
        local.unlink()
    return {
        "relative_path": f"{DATASET_SUBSET}/{relative}",
        "bytes": size,
        "sha256": digest,
        "s3_uri": f"s3://{bucket}/{key}",
        **existing,
    }


def main() -> None:
    args = parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("--workers must be 1..8")
    if args.manifest.exists():
        raise FileExistsError(f"refusing to overwrite {args.manifest}")
    files = list_files()
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3 = session.client("s3")
    raw = RAW_PREFIX.removeprefix("s3://")
    bucket, key_root = raw.split("/", 1)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    objects: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process,
                row,
                args.work_dir,
                s3,
                bucket,
                key_root,
                args.retain_local,
            ): row
            for row in files
        }
        for future in as_completed(futures):
            objects.append(future.result())
            print(json.dumps({"mirrored": len(objects), "total": len(files)}), flush=True)
    objects.sort(key=lambda item: item["relative_path"])
    manifest: dict[str, Any] = {
        "schema_version": "task421-lehome-raw-manifest/1",
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "dataset_subset": DATASET_SUBSET,
        "raw_prefix": RAW_PREFIX,
        "object_count": len(objects),
        "total_bytes": sum(item["bytes"] for item in objects),
        "objects": objects,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: manifest[key] for key in ("object_count", "total_bytes", "manifest_sha256")}))


if __name__ == "__main__":
    main()
