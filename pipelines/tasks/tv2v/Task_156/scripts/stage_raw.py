#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    ACQUISITION_ARCHIVE,
    ACQUISITION_ARCHIVE_BYTES,
    ACQUISITION_ARCHIVE_SHA256,
    ACQUISITION_REPOSITORY,
    ACQUISITION_REVISION,
    HF_REPOSITORY,
    HF_REVISION,
    RAW_S3_PREFIX,
    SOURCE_SPLITS,
)


@dataclass(frozen=True)
class LocalObject:
    path: Path
    relative_path: str
    size: int
    sha256: str


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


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


def _normalize_root(root: Path) -> Path:
    root = root.resolve()
    if all((root / split).is_dir() for split in SOURCE_SPLITS):
        return root
    candidates = [
        child
        for child in root.iterdir()
        if child.is_dir() and all((child / split).is_dir() for split in SOURCE_SPLITS)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(f"Could not find train and valid_u below {root}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _discover(root: Path, workers: int) -> tuple[LocalObject, ...]:
    required_root_files = ("LICENSE", "SOURCE.json")
    missing = [name for name in required_root_files if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Raw root is missing required provenance files: {missing}")
    paths = [root / name for name in required_root_files]
    for split in SOURCE_SPLITS:
        split_root = root / split
        if not (split_root / "JPEGImages").is_dir():
            raise ValueError(f"Missing {split}/JPEGImages")
        for name in ("meta_expressions.json", "mask_dict.json"):
            if not (split_root / name).is_file():
                raise ValueError(f"Missing {split}/{name}")
        paths.extend(path for path in split_root.rglob("*") if path.is_file())
    paths = sorted(set(paths), key=lambda path: path.relative_to(root).as_posix())
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_sha256, path): path for path in paths}
        digests: dict[Path, str] = {}
        for completed, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            digests[path] = future.result()
            if completed % 10_000 == 0 or completed == len(futures):
                print(
                    f"hashed={completed}/{len(futures)}",
                    file=sys.stderr,
                    flush=True,
                )
    return tuple(
        LocalObject(
            path=path,
            relative_path=path.relative_to(root).as_posix(),
            size=path.stat().st_size,
            sha256=digests[path],
        )
        for path in paths
    )


def _head_or_none(client: Any, *, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return None
        raise


def _verify_head(
    item: LocalObject,
    *,
    key: str,
    head: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    metadata = head.get("Metadata", {})
    if int(head["ContentLength"]) != item.size:
        raise FileExistsError(f"Existing object size differs: {key}")
    if metadata.get("source-sha256") != item.sha256:
        raise FileExistsError(f"Existing object source-sha256 differs: {key}")
    if metadata.get("upstream-revision") != HF_REVISION:
        raise FileExistsError(f"Existing object revision differs: {key}")
    return {
        "relative_path": item.relative_path,
        "bytes": item.size,
        "sha256": item.sha256,
        "s3_key": key,
        "version_id": head.get("VersionId"),
        "etag": str(head.get("ETag", "")).strip('"'),
        "status": status,
    }


def _stage_one(
    client: Any,
    item: LocalObject,
    *,
    bucket: str,
    prefix: str,
) -> dict[str, Any]:
    key = f"{prefix}/{item.relative_path}"
    existing = _head_or_none(client, bucket=bucket, key=key)
    if existing is not None:
        return _verify_head(item, key=key, head=existing, status="verified-existing")
    content_type = mimetypes.guess_type(item.path.name)[0] or "application/octet-stream"
    metadata = {
        "source-sha256": item.sha256,
        "upstream-repository": HF_REPOSITORY,
        "upstream-revision": HF_REVISION,
    }
    with item.path.open("rb") as stream:
        try:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                ContentLength=item.size,
                ContentType=content_type,
                Metadata=metadata,
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                raise
            raise FileExistsError(f"Concurrent Raw object collision: {key}") from error
    head = client.head_object(Bucket=bucket, Key=key)
    return _verify_head(item, key=key, head=head, status="uploaded")


def _put_manifest(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    payload: bytes,
    digest: str,
) -> dict[str, Any]:
    key = f"{prefix}/_SOURCE_INVENTORY.{digest}.json"
    existing = _head_or_none(client, bucket=bucket, key=key)
    if existing is None:
        try:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=payload,
                ContentType="application/json; charset=utf-8",
                Metadata={
                    "inventory-sha256": digest,
                    "upstream-revision": HF_REVISION,
                },
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 412:
                raise
            raise FileExistsError(f"Concurrent inventory collision: {key}") from error
        existing = client.head_object(Bucket=bucket, Key=key)
    if int(existing["ContentLength"]) != len(payload):
        raise FileExistsError("Existing source inventory byte count differs")
    if existing.get("Metadata", {}).get("inventory-sha256") != digest:
        raise FileExistsError("Existing source inventory digest differs")
    return {
        "s3_key": key,
        "bytes": len(payload),
        "sha256": digest,
        "version_id": existing.get("VersionId"),
        "etag": str(existing.get("ETag", "")).strip('"'),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "No-overwrite staging of Task 156 MeViSv2 text/GT train and valid_u "
            "to Raw S3"
        )
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--raw-s3-prefix", default=RAW_S3_PREFIX)
    parser.add_argument("--aws-profile")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    root = _normalize_root(args.raw_root)
    objects = _discover(root, args.workers)
    bucket, prefix = _parse_s3_prefix(args.raw_s3_prefix.rstrip("/"))
    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    client = session.client(
        "s3",
        config=BotoConfig(
            max_pool_connections=args.workers,
            retries={"max_attempts": 8, "mode": "adaptive"},
        ),
    )
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _stage_one,
                client,
                item,
                bucket=bucket,
                prefix=prefix,
            ): item
            for item in objects
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            records.append(future.result())
            if completed % 1_000 == 0 or completed == len(futures):
                print(
                    f"staged_or_verified={completed}/{len(futures)}",
                    file=sys.stderr,
                    flush=True,
                )
    records.sort(key=lambda item: item["relative_path"])
    status_counts: dict[str, int] = {}
    for record in records:
        status = record["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    object_identities = [
        {key: value for key, value in record.items() if key != "status"}
        for record in records
    ]
    source_inventory: dict[str, Any] = {
        "schema_version": "task-156-raw-source-inventory/1",
        "source": {
            "repository": HF_REPOSITORY,
            "revision": HF_REVISION,
            "acquisition_repository": ACQUISITION_REPOSITORY,
            "acquisition_revision": ACQUISITION_REVISION,
            "acquisition_archive": ACQUISITION_ARCHIVE,
            "acquisition_archive_bytes": ACQUISITION_ARCHIVE_BYTES,
            "acquisition_archive_sha256": ACQUISITION_ARCHIVE_SHA256,
            "retained_splits": list(SOURCE_SPLITS),
        },
        "destination": args.raw_s3_prefix.rstrip("/") + "/",
        "payload_object_count": len(object_identities),
        "payload_bytes": sum(record["bytes"] for record in object_identities),
        "objects": object_identities,
    }
    inventory_payload = _canonical_bytes(source_inventory) + b"\n"
    inventory_digest = hashlib.sha256(inventory_payload).hexdigest()
    report = {
        **source_inventory,
        "inventory_object": _put_manifest(
            client,
            bucket=bucket,
            prefix=prefix,
            payload=inventory_payload,
            digest=inventory_digest,
        ),
        "staging_status_counts": dict(sorted(status_counts.items())),
        "result": "PASS",
    }
    report_payload = (
        json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    _write_same_or_fail(args.report.resolve(), report_payload)
    summary = {
        "schema_version": report["schema_version"],
        "destination": report["destination"],
        "payload_object_count": report["payload_object_count"],
        "payload_bytes": report["payload_bytes"],
        "inventory_object": report["inventory_object"],
        "staging_status_counts": report["staging_status_counts"],
        "result": report["result"],
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, FileExistsError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
