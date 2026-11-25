#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import boto3
from botocore.exceptions import ClientError
from huggingface_hub import HfApi, hf_hub_url

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import RAW_S3_PREFIX

HF_REPOSITORY = "l-lt/LaSOT"
HF_REPOSITORY_TYPE = "dataset"
HF_REVISION = "a97464600e8c1ab91eb91a47332a20732830585e"
EXPECTED_ZIP_COUNT = 70
EXPECTED_FILENAMES = {"training_set.txt", "testing_set.txt"}
EXPECTED_SOURCE_BYTES = 247_982_219_147
MULTIPART_CHUNK_BYTES = 64 * 1024 * 1024
DOWNLOAD_ATTEMPTS = 4


@dataclass(frozen=True)
class SourceObject:
    filename: str
    size: int
    sha256: str
    url: str
    inline_payload: bytes | None = None


def _write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary report collision: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    remainder = uri[5:]
    bucket, separator, prefix = remainder.partition("/")
    if not separator or not bucket or not prefix.strip("/"):
        raise ValueError(f"S3 URI must include bucket and prefix: {uri}")
    return bucket, prefix.strip("/")


def _request_bytes(
    url: str,
    *,
    start: int | None = None,
    end: int | None = None,
) -> bytes:
    headers = {"User-Agent": "Task-150-LaSOT-Raw-Stager/1"}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    expected = None if start is None or end is None else end - start + 1
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with urlopen(Request(url, headers=headers), timeout=120) as response:
                if expected is not None and response.status != 206:
                    raise OSError(
                        f"Upstream ignored Range request {start}-{end}: "
                        f"HTTP {response.status}"
                    )
                payload = response.read(
                    expected + 1 if expected is not None else None
                )
            if expected is not None and len(payload) != expected:
                raise OSError(
                    f"Short upstream range {start}-{end}: "
                    f"{len(payload)} != {expected}"
                )
            return payload
        except (HTTPError, OSError, TimeoutError, URLError):
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(attempt * 2)
    raise AssertionError("unreachable")


def _source_objects() -> tuple[SourceObject, ...]:
    items = list(
        HfApi().list_repo_tree(
            HF_REPOSITORY,
            repo_type=HF_REPOSITORY_TYPE,
            revision=HF_REVISION,
            recursive=False,
            expand=True,
        )
    )
    files = {
        item.path: item
        for item in items
        if item.path.endswith(".zip") or item.path in EXPECTED_FILENAMES
    }
    zip_names = {name for name in files if name.endswith(".zip")}
    if len(zip_names) != EXPECTED_ZIP_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ZIP_COUNT} root ZIPs at {HF_REVISION}, "
            f"found {len(zip_names)}"
        )
    if EXPECTED_FILENAMES - set(files):
        raise ValueError(
            f"Missing split files: {sorted(EXPECTED_FILENAMES - set(files))}"
        )
    results: list[SourceObject] = []
    for filename in sorted(files, key=str.casefold):
        item = files[filename]
        url = hf_hub_url(
            HF_REPOSITORY,
            filename,
            repo_type=HF_REPOSITORY_TYPE,
            revision=HF_REVISION,
        )
        if item.lfs is not None:
            sha256 = item.lfs.sha256
            payload = None
        else:
            payload = _request_bytes(url)
            if len(payload) != item.size:
                raise ValueError(
                    f"Upstream size mismatch for {filename}: "
                    f"{len(payload)} != {item.size}"
                )
            sha256 = hashlib.sha256(payload).hexdigest()
        results.append(
            SourceObject(
                filename=filename,
                size=int(item.size),
                sha256=sha256,
                url=url,
                inline_payload=payload,
            )
        )
    if sum(item.size for item in results) != EXPECTED_SOURCE_BYTES:
        raise ValueError(
            f"Pinned source byte count mismatch: "
            f"{sum(item.size for item in results)} != {EXPECTED_SOURCE_BYTES}"
        )
    return tuple(results)


def _head_or_none(client: Any, *, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return None
        raise


def _verified_record(
    source: SourceObject,
    *,
    key: str,
    head: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    metadata = head.get("Metadata", {})
    if int(head["ContentLength"]) != source.size:
        raise FileExistsError(
            f"Existing s3:// object size differs for {key}: "
            f"{head['ContentLength']} != {source.size}"
        )
    if metadata.get("upstream-sha256") != source.sha256:
        raise FileExistsError(
            f"Existing s3:// object lacks matching upstream-sha256: {key}"
        )
    if metadata.get("upstream-revision") != HF_REVISION:
        raise FileExistsError(
            f"Existing s3:// object lacks matching upstream revision: {key}"
        )
    return {
        "filename": source.filename,
        "bytes": source.size,
        "sha256": source.sha256,
        "s3_key": key,
        "version_id": head.get("VersionId"),
        "etag": str(head.get("ETag", "")).strip('"'),
        "status": status,
    }


def _metadata(source: SourceObject) -> dict[str, str]:
    return {
        "upstream-repo": HF_REPOSITORY,
        "upstream-revision": HF_REVISION,
        "upstream-sha256": source.sha256,
    }


def _stage_one(
    client: Any,
    source: SourceObject,
    *,
    bucket: str,
    prefix: str,
) -> dict[str, Any]:
    key = f"{prefix}/{source.filename}"
    existing = _head_or_none(client, bucket=bucket, key=key)
    if existing is not None:
        return _verified_record(
            source,
            key=key,
            head=existing,
            status="verified-existing",
        )
    if source.inline_payload is not None:
        try:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=source.inline_payload,
                ContentType="text/plain; charset=utf-8",
                Metadata=_metadata(source),
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                raise
            raise FileExistsError(f"Concurrent Raw object collision: {key}") from error
    else:
        created = client.create_multipart_upload(
            Bucket=bucket,
            Key=key,
            ContentType="application/zip",
            Metadata=_metadata(source),
        )
        upload_id = created["UploadId"]
        parts: list[dict[str, Any]] = []
        digest = hashlib.sha256()
        try:
            for part_number, start in enumerate(
                range(0, source.size, MULTIPART_CHUNK_BYTES),
                start=1,
            ):
                end = min(source.size, start + MULTIPART_CHUNK_BYTES) - 1
                payload = _request_bytes(source.url, start=start, end=end)
                digest.update(payload)
                response = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_number,
                    Body=payload,
                )
                parts.append(
                    {"PartNumber": part_number, "ETag": response["ETag"]}
                )
            actual_sha256 = digest.hexdigest()
            if actual_sha256 != source.sha256:
                raise ValueError(
                    f"Upstream SHA-256 mismatch for {source.filename}: "
                    f"{actual_sha256} != {source.sha256}"
                )
            client.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                IfNoneMatch="*",
            )
        except BaseException:
            client.abort_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
            )
            raise
    head = client.head_object(Bucket=bucket, Key=key)
    return _verified_record(
        source,
        key=key,
        head=head,
        status="uploaded",
    )


def _put_inventory(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    records: list[dict[str, Any]],
) -> tuple[str, str, dict[str, Any]]:
    inventory_records = [
        {key: value for key, value in record.items() if key != "status"}
        for record in records
    ]
    inventory = {
        "schema_version": "task-150-raw-source-inventory/1",
        "dataset": "LaSOT-CVPR2019",
        "upstream": {
            "repository": HF_REPOSITORY,
            "repository_type": HF_REPOSITORY_TYPE,
            "revision": HF_REVISION,
        },
        "raw_prefix": RAW_S3_PREFIX.rstrip("/") + "/",
        "object_count": len(inventory_records),
        "total_bytes": sum(item["bytes"] for item in inventory_records),
        "objects": sorted(
            inventory_records, key=lambda item: item["filename"].casefold()
        ),
        "integrity": (
            "Each new object was completed only after the ordered upstream byte "
            "stream matched its fixed SHA-256; existing objects require matching "
            "size, upstream SHA-256 metadata, and revision metadata."
        ),
    }
    payload = (
        json.dumps(inventory, ensure_ascii=False, sort_keys=True, indent=2).encode(
            "utf-8"
        )
        + b"\n"
    )
    digest = hashlib.sha256(payload).hexdigest()
    key = f"{prefix}/source-inventory/{digest}.json"
    existing = _head_or_none(client, bucket=bucket, key=key)
    if existing is None:
        try:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=payload,
                ContentType="application/json",
                Metadata={"inventory-sha256": digest},
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                raise
            raise FileExistsError(
                f"Concurrent source inventory collision: {key}"
            ) from error
    else:
        get_arguments: dict[str, Any] = {"Bucket": bucket, "Key": key}
        if existing.get("VersionId") is not None:
            get_arguments["VersionId"] = existing["VersionId"]
        response = client.get_object(**get_arguments)
        if response["Body"].read() != payload:
            raise FileExistsError(f"Source inventory collision: {key}")
    head = client.head_object(Bucket=bucket, Key=key)
    return f"s3://{bucket}/{key}", digest, head


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream the exact pinned LaSOT conference source to Task 150 Raw S3 "
            "without a local full-dataset copy"
        )
    )
    parser.add_argument(
        "--aws-profile",
        help=(
            "Optional local AWS profile; omit when approved environment "
            "credentials exist"
        ),
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 1 <= args.workers <= 4:
        raise ValueError("--workers must be between 1 and 4")
    bucket, prefix = _parse_s3_prefix(RAW_S3_PREFIX)
    client = boto3.Session(profile_name=args.aws_profile).client(
        "s3",
        region_name="us-east-2",
    )
    sources = _source_objects()
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _stage_one,
                client,
                source,
                bucket=bucket,
                prefix=prefix,
            ): source
            for source in sources
        }
        for future in as_completed(futures):
            source = futures[future]
            record = future.result()
            records.append(record)
            print(
                f"{record['status']}\t{source.filename}\t"
                f"{source.size}\t{source.sha256}",
                flush=True,
            )
    inventory_uri, inventory_sha256, inventory_head = _put_inventory(
        client,
        bucket=bucket,
        prefix=prefix,
        records=records,
    )
    report = {
        "schema_version": "task-150-raw-staging-report/1",
        "raw_prefix": RAW_S3_PREFIX.rstrip("/") + "/",
        "source_inventory_uri": inventory_uri,
        "source_inventory_sha256": inventory_sha256,
        "source_inventory_version_id": inventory_head.get("VersionId"),
        "source_inventory_etag": str(inventory_head.get("ETag", "")).strip('"'),
        "object_count": len(records),
        "total_bytes": sum(item["bytes"] for item in records),
        "uploaded_count": sum(item["status"] == "uploaded" for item in records),
        "verified_existing_count": sum(
            item["status"] == "verified-existing" for item in records
        ),
    }
    payload = json.dumps(report, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    _write_same_or_fail(args.report.resolve(), payload)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
