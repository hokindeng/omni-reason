#!/usr/bin/env python3
"""Register exact TartanAir left RGB/depth archives in versioned TV2V Raw."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit, sha256_file, write_json_create_only
from src.pipeline.config import load_config, load_source_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=TASK_ROOT / "config" / "sample.json",
    )
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--pipeline-commit")
    return parser.parse_args()


def _download(
    source: dict[str, Any],
    *,
    base_url: str,
    cache_root: Path,
) -> Path:
    archive_root = cache_root / "origin"
    archive_root.mkdir(parents=True, exist_ok=True)
    destination = archive_root / f"{source['sha256']}.zip"
    if destination.exists():
        if (
            not destination.is_file()
            or destination.stat().st_size != source["bytes"]
            or sha256_file(destination) != source["sha256"]
        ):
            raise FileExistsError(f"origin cache collision differs: {destination}")
        return destination
    partial = destination.with_suffix(".zip.partial")
    url = f"{base_url}{quote(source['path'])}?download=true"
    digest = hashlib.sha256()
    size = partial.stat().st_size if partial.exists() else 0
    if size > source["bytes"]:
        raise FileExistsError(f"origin partial exceeds expected size: {partial}")
    if partial.exists():
        with partial.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    else:
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.touch(mode=0o600)
    retries = 0
    while size < source["bytes"]:
        headers = {"User-Agent": "tv2v-task502-raw-stage/1"}
        if size:
            headers["Range"] = f"bytes={size}-"
        request = Request(url, headers=headers)
        before = size
        try:
            with (
                urlopen(request, timeout=120) as response,
                partial.open("ab") as handle,
            ):
                status = getattr(response, "status", None)
                if size and status != 206:
                    raise ValueError("origin server ignored the resume Range request")
                content_range = response.headers.get("Content-Range")
                if size and (
                    content_range is None
                    or not content_range.startswith(f"bytes {size}-")
                ):
                    raise ValueError("origin resume Content-Range differs")
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                    if size > source["bytes"]:
                        raise ValueError(
                            "origin response exceeds expected archive size"
                        )
        except (OSError, TimeoutError, URLError) as error:
            retries += 1
            if retries >= 8:
                raise RuntimeError(
                    f"origin archive download exhausted retries: {source['path']}"
                ) from error
            time.sleep(min(60, 2**retries))
            continue
        if size == before:
            raise RuntimeError(
                f"origin archive download made no progress: {source['path']}"
            )
        retries = 0
    if (size, digest.hexdigest()) != (source["bytes"], source["sha256"]):
        raise ValueError(f"origin archive identity differs: {source['path']}")
    partial.rename(destination)
    return destination


def _head_or_none(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    from botocore.exceptions import ClientError

    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _readback_digest(
    client: Any,
    bucket: str,
    key: str,
    version_id: str,
) -> tuple[str, int]:
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: response["Body"].read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _multipart_create_only(
    path: Path,
    source: dict[str, Any],
    *,
    bucket: str,
    key: str,
    client: Any,
) -> dict[str, Any] | None:
    from botocore.exceptions import ClientError

    started = client.create_multipart_upload(
        Bucket=bucket,
        Key=key,
        ServerSideEncryption="AES256",
        Metadata={
            "sha256": source["sha256"],
            "origin-path": source["path"],
        },
    )
    upload_id = started["UploadId"]
    parts = []
    completed = False
    try:
        with path.open("rb") as handle:
            part_number = 1
            while chunk := handle.read(128 * 1024 * 1024):
                response = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    PartNumber=part_number,
                    UploadId=upload_id,
                    Body=chunk,
                )
                parts.append({"PartNumber": part_number, "ETag": response["ETag"]})
                part_number += 1
        try:
            response = client.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {
                "PreconditionFailed",
                "412",
                "ConditionalRequestConflict",
                "409",
            }:
                raise
            return None
        completed = True
        return response
    finally:
        if not completed:
            try:
                client.abort_multipart_upload(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                )
            except ClientError:
                pass


def _publish(
    path: Path,
    source: dict[str, Any],
    *,
    bucket: str,
    prefix: str,
    client: Any,
) -> dict[str, Any]:
    key = f"{prefix}{source['path']}"
    head = _head_or_none(client, bucket, key)
    status = "skipped-valid"
    if head is None:
        response = _multipart_create_only(
            path,
            source,
            bucket=bucket,
            key=key,
            client=client,
        )
        if response is not None:
            status = "created"
            if not response.get("VersionId"):
                raise RuntimeError(f"Raw upload returned no VersionId: {key}")
        head = _head_or_none(client, bucket, key)
        if head is None:
            raise RuntimeError(f"Raw object absent after create attempt: {key}")
    version_id = head.get("VersionId")
    if not version_id:
        raise RuntimeError(f"Raw object has no VersionId: {key}")
    if int(head["ContentLength"]) != source["bytes"]:
        raise FileExistsError(f"Raw object size differs: s3://{bucket}/{key}")
    digest, size = _readback_digest(client, bucket, key, version_id)
    if (size, digest) != (source["bytes"], source["sha256"]):
        raise FileExistsError(f"Raw object readback differs: s3://{bucket}/{key}")
    exact = client.head_object(Bucket=bucket, Key=key, VersionId=version_id)
    return {
        "path": source["path"],
        "bytes": source["bytes"],
        "sha256": source["sha256"],
        "s3_uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "etag": exact["ETag"].strip('"'),
        "status": status,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    source_manifest = load_source_manifest(config, args.config)
    if args.destination_s3_uri != source_manifest["raw_s3_prefix"]:
        raise ValueError("destination must equal the canonical Task 502 Raw prefix")
    parsed = urlparse(args.destination_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("destination must be an S3 URI")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.pipeline_commit is not None and args.pipeline_commit != commit:
        raise ValueError("--pipeline-commit must equal the clean checked-out HEAD")

    import boto3

    client = boto3.client("s3", region_name="us-east-2")
    prefix = parsed.path.strip("/") + "/"
    results: list[dict[str, Any]] = []
    sources = sorted(
        (
            source
            for pair in source_manifest["archive_pairs"]
            for source in (pair["image"], pair["depth"])
        ),
        key=lambda source: source["path"],
    )
    for index, source in enumerate(sources, 1):
        print(f"[{index}/{len(sources)}] {source['path']}", flush=True)
        archive = _download(
            source,
            base_url=source_manifest["origin_base_url"],
            cache_root=args.cache_root,
        )
        results.append(
            _publish(
                archive,
                source,
                bucket=parsed.netloc,
                prefix=prefix,
                client=client,
            )
        )
    manifest = {
        "schema": "task502-tartanair-raw-manifest/1",
        "pipeline_commit": commit,
        "source_manifest_sha256": config["source_manifest_sha256"],
        "raw_s3_prefix": source_manifest["raw_s3_prefix"],
        "objects": [
            {key: result[key] for key in result if key != "status"}
            for result in results
        ],
    }
    manifest_action = write_json_create_only(args.output_manifest, manifest)
    print(
        json.dumps(
            {
                "status": "PASS",
                "objects": len(results),
                "bytes": sum(result["bytes"] for result in results),
                "created": sum(result["status"] == "created" for result in results),
                "skipped": sum(
                    result["status"] == "skipped-valid" for result in results
                ),
                "manifest_action": manifest_action,
                "manifest": str(args.output_manifest),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
