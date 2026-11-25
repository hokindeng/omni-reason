#!/usr/bin/env python3
"""Ingest the fixed, task-relevant SoftVTBench snapshot into canonical Raw S3."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline.config import DATASET, RAW_S3_URI, SOURCE_REVISION, SUBSETS
from src.pipeline.contracts import sha256_file

EXPECTED_OBJECTS = 12_004
EXPECTED_BYTES = 2_287_324_271
MANIFEST_NAME = "raw_manifest.json"
MEDIA_SUFFIXES = (
    "_eye_in_hand_rgb.mp4",
    "_gsmini_left_markers_rgb.mp4",
    "_gsmini_right_markers_rgb.mp4",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--destination-s3-uri", default=RAW_S3_URI)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pipeline-commit")
    return parser.parse_args()


def _next_link(header: str | None) -> str | None:
    if not header:
        return None
    for part in header.split(","):
        fields = [value.strip() for value in part.split(";")]
        if len(fields) > 1 and fields[1] == 'rel="next"':
            return fields[0].removeprefix("<").removesuffix(">")
    return None


def _source_inventory() -> list[dict[str, Any]]:
    url = (
        f"https://huggingface.co/api/datasets/{DATASET}/tree/{SOURCE_REVISION}"
        "?recursive=true&expand=false&limit=1000"
    )
    selected: list[dict[str, Any]] = []
    while url:
        request = Request(url, headers={"User-Agent": "tv2v-task627-raw-stage/1"})
        with urlopen(request, timeout=120) as response:
            page = json.load(response)
            url = _next_link(response.headers.get("Link"))
        for item in page:
            path = item.get("path")
            if item.get("type") != "file" or not isinstance(path, str):
                continue
            subset = path.split("/", 1)[0]
            if subset not in SUBSETS:
                continue
            if path == f"{subset}/manifest.jsonl" or path.endswith(MEDIA_SUFFIXES):
                selected.append({"path": path, "bytes": int(item["size"])})
    selected.sort(key=lambda item: item["path"])
    if len(selected) != EXPECTED_OBJECTS or sum(item["bytes"] for item in selected) != EXPECTED_BYTES:
        raise ValueError("fixed SoftVTBench task-relevant inventory census differs")
    if len({item["path"] for item in selected}) != len(selected):
        raise ValueError("source inventory contains duplicate paths")
    return selected


def _download(source: dict[str, Any], cache_root: Path) -> tuple[Path, str]:
    cache_root.mkdir(parents=True, exist_ok=True)
    token = hashlib.sha256(source["path"].encode("utf-8")).hexdigest()
    destination = cache_root / token
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != source["bytes"]:
            raise FileExistsError(f"origin cache collision differs: {destination}")
        return destination, sha256_file(destination)
    partial = destination.with_suffix(".partial")
    if partial.exists():
        partial.unlink()
    origin = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/{SOURCE_REVISION}/"
        f"{quote(source['path'], safe='/')}?download=true"
    )
    for attempt in range(1, 11):
        digest = hashlib.sha256()
        size = 0
        try:
            request = Request(origin, headers={"User-Agent": "tv2v-task627-raw-stage/1"})
            with urlopen(request, timeout=180) as response, partial.open("xb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size != source["bytes"]:
                raise ValueError(f"origin size differs: {source['path']}")
            partial.rename(destination)
            return destination, digest.hexdigest()
        except (HTTPError, URLError, OSError, TimeoutError) as error:
            if partial.exists():
                partial.unlink()
            if isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 10:
                raise
            retry_after = error.headers.get("Retry-After") if isinstance(error, HTTPError) else None
            delay = int(retry_after) if retry_after and retry_after.isdigit() else 0
            time.sleep(min(120, max(delay, 30 if isinstance(error, HTTPError) and error.code == 429 else 2**attempt)))
    raise AssertionError("unreachable")


def _head_or_none(s3: Any, bucket: str, key: str) -> dict[str, Any] | None:
    from botocore.exceptions import ClientError

    try:
        return s3.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _readback(s3: Any, bucket: str, key: str, version_id: str) -> tuple[int, str]:
    response = s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    size = 0
    try:
        while chunk := response["Body"].read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    finally:
        response["Body"].close()
    return size, digest.hexdigest()


def _publish_one(source: dict[str, Any], cache_root: Path, s3: Any, bucket: str, prefix: str) -> dict[str, Any]:
    from botocore.exceptions import ClientError

    key = prefix + source["path"]
    head = _head_or_none(s3, bucket, key)
    if head is not None:
        digest = head.get("Metadata", {}).get("sha256", "")
        if (len(digest) != 64 or head.get("Metadata", {}).get("source-revision") != SOURCE_REVISION
                or head.get("ContentLength") != source["bytes"]
                or head.get("ServerSideEncryption") != "AES256"):
            raise FileExistsError(f"existing Raw object metadata differs: s3://{bucket}/{key}")
        version_id = head.get("VersionId")
        if not version_id or _readback(s3, bucket, key, version_id) != (source["bytes"], digest):
            raise FileExistsError(f"existing Raw object identity differs: s3://{bucket}/{key}")
        return {"path": source["path"], "bytes": source["bytes"], "sha256": digest,
                "version_id": version_id, "status": "skipped-valid"}

    path, digest = _download(source, cache_root)
    status = "created"
    try:
        with path.open("rb") as handle:
            response = s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ContentLength=source["bytes"],
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
                ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
                Metadata={"sha256": digest, "source-revision": SOURCE_REVISION},
            )
        if not response.get("VersionId"):
            raise RuntimeError(f"Raw upload returned no VersionId: {key}")
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412", "ConditionalRequestConflict", "409"}:
            raise
        status = "skipped-valid"
    head = _head_or_none(s3, bucket, key)
    if (head is None or not head.get("VersionId") or head.get("ContentLength") != source["bytes"]
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("Metadata", {}).get("source-revision") != SOURCE_REVISION):
        raise RuntimeError(f"Raw object identity or storage contract differs: {key}")
    version_id = head["VersionId"]
    observed_size, observed_digest = _readback(s3, bucket, key, version_id)
    if (observed_size, observed_digest) != (source["bytes"], digest):
        raise FileExistsError(f"Raw object identity differs: s3://{bucket}/{key}")
    path.unlink()
    return {"path": source["path"], "bytes": source["bytes"], "sha256": digest, "version_id": version_id, "status": status}


def _publish_manifest(path: Path, s3: Any, bucket: str, key: str) -> dict[str, str]:
    from botocore.exceptions import ClientError

    body = path.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    head = _head_or_none(s3, bucket, key)
    status = "skipped-valid"
    if head is None:
        try:
            response = s3.put_object(Bucket=bucket, Key=key, Body=body, ContentLength=len(body), ServerSideEncryption="AES256", IfNoneMatch="*", ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"), Metadata={"sha256": digest})
            if not response.get("VersionId"):
                raise RuntimeError("Raw manifest upload returned no VersionId")
            status = "created"
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412", "ConditionalRequestConflict", "409"}:
                raise
        head = _head_or_none(s3, bucket, key)
    if head is None or not head.get("VersionId"):
        raise RuntimeError("Raw manifest is absent or unversioned")
    size, observed = _readback(s3, bucket, key, head["VersionId"])
    if (size, observed) != (len(body), digest):
        raise FileExistsError("Raw manifest identity differs")
    return {"s3_uri": f"s3://{bucket}/{key}", "version_id": head["VersionId"], "sha256": digest, "status": status}


def main() -> None:
    args = parse_args()
    if args.destination_s3_uri != RAW_S3_URI:
        raise ValueError("destination must equal canonical Task 627 Raw prefix")
    if not 1 <= args.workers <= 32:
        raise ValueError("--workers must be between 1 and 32")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.pipeline_commit is not None and args.pipeline_commit != commit:
        raise ValueError("--pipeline-commit must equal clean checked-out HEAD")
    parsed = urlparse(RAW_S3_URI)
    prefix = parsed.path.lstrip("/")
    import boto3

    s3 = boto3.client("s3", region_name="us-east-2")
    inventory = _source_inventory()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_publish_one, source, args.cache_root, s3, parsed.netloc, prefix) for source in inventory]
        try:
            for completed, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if completed % 100 == 0 or completed == len(futures):
                    print(f"[{completed}/{len(futures)}] Raw objects verified", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    results.sort(key=lambda item: item["path"])
    manifest = {
        "schema": "task627-raw-manifest/1",
        "dataset": DATASET,
        "source_revision": SOURCE_REVISION,
        "pipeline_commit": commit,
        "raw_s3_uri": RAW_S3_URI,
        "objects": [{key: item[key] for key in ("path", "bytes", "sha256", "version_id")} for item in results],
    }
    if args.output_manifest.exists():
        raise FileExistsError(args.output_manifest)
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    receipt = _publish_manifest(args.output_manifest, s3, parsed.netloc, prefix + MANIFEST_NAME)
    print(json.dumps({"status": "PASS", "objects": len(results), "bytes": sum(item["bytes"] for item in results), "created": sum(item["status"] == "created" for item in results), "skipped": sum(item["status"] == "skipped-valid" for item in results), "manifest": receipt}, indent=2))


if __name__ == "__main__":
    main()
