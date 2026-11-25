#!/usr/bin/env python3
"""Seal two local Task 279 sources against exact versioned canonical Raw S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

BUCKET = "__OMNI_TV2V_BUCKET__"
READ_CHUNK_SIZE = 8 * 1024 * 1024


def write_new(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise FileExistsError(f"refusing inventory symlink: {path}")
    if path.exists():
        if path.is_file() and path.read_text(encoding="utf-8") == payload:
            return
        raise FileExistsError(f"refusing to overwrite different inventory: {path}")
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def stream_sha256(body: Any) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    try:
        while True:
            chunk = body.read(READ_CHUNK_SIZE)
            if not chunk:
                break
            if not isinstance(chunk, bytes):
                raise TypeError("S3 body returned a non-bytes chunk")
            size += len(chunk)
            digest.update(chunk)
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close()
    return size, digest.hexdigest()


def s3_client(profile: str | None) -> Any:
    try:
        import boto3
    except ImportError as error:
        raise ValueError(
            "boto3 is required; install the task requirements lock first"
        ) from error
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client("s3")


def verify_exact_object(
    client: Any,
    *,
    role: str,
    relative_path: str,
    expected_size: int,
    expected_sha256: str,
    raw_s3_prefix: str,
) -> dict[str, Any]:
    s3_uri = f"{raw_s3_prefix}{relative_path}"
    expected_bucket_prefix = f"s3://{BUCKET}/"
    if not s3_uri.startswith(expected_bucket_prefix):
        raise ValueError("canonical Raw URI is outside the frozen bucket")
    key = s3_uri.removeprefix(expected_bucket_prefix)
    head = client.head_object(Bucket=BUCKET, Key=key)
    version_id = head.get("VersionId")
    etag = str(head.get("ETag") or "").strip('"')
    if not isinstance(version_id, str) or not version_id or version_id == "null":
        raise ValueError(f"canonical Raw object has no VersionId: {role}")
    if int(head.get("ContentLength", -1)) != expected_size:
        raise ValueError(f"canonical Raw object size differs from local lock: {role}")
    exact_head = client.head_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    if (
        exact_head.get("VersionId") != version_id
        or int(exact_head.get("ContentLength", -1)) != expected_size
        or str(exact_head.get("ETag") or "").strip('"') != etag
    ):
        raise ValueError(f"exact Raw version identity changed during verification: {role}")
    response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    if response.get("VersionId") != version_id:
        raise ValueError(f"Raw GET did not bind the requested VersionId: {role}")
    observed_size, observed_sha256 = stream_sha256(response["Body"])
    if observed_size != expected_size or observed_sha256 != expected_sha256:
        raise ValueError(f"exact-version Raw readback differs from local lock: {role}")
    return {
        "role": role,
        "relative_path": relative_path,
        "s3_uri": s3_uri,
        "s3_key": key,
        "version_id": version_id,
        "etag": etag,
        "size_bytes": expected_size,
        "sha256": expected_sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hdf5", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    args = parser.parse_args()

    from src.pipeline.config import DEFAULT_CONFIG
    from src.pipeline.source import SourceObject, audit_source, canonical_sha256

    config = DEFAULT_CONFIG
    source_hdf5 = args.source_hdf5.resolve()
    annotation = args.annotation.resolve()
    source_audit = audit_source(source_hdf5, annotation, config=config)
    if (
        source_audit.size_bytes != config.expected_size_bytes
        or source_audit.sha256 != config.expected_sha256
        or source_audit.annotation_sha256 != config.expected_annotation_sha256
    ):
        raise ValueError("local source audit differs from the frozen Task 279 locks")

    client = s3_client(args.aws_profile)
    specifications = (
        (
            "trajectory_hdf5",
            config.trajectory_raw_relative_path,
            config.expected_size_bytes,
            config.expected_sha256,
        ),
        (
            "official_sidecar_annotation",
            config.annotation_raw_relative_path,
            config.expected_annotation_size_bytes,
            config.expected_annotation_sha256,
        ),
    )
    objects = [
        SourceObject.from_record(
            verify_exact_object(
                client,
                role=role,
                relative_path=relative_path,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                raw_s3_prefix=config.raw_s3_prefix,
            ),
            config=config,
        ).safe_record()
        for role, relative_path, expected_size, expected_sha256 in specifications
    ]
    inventory: dict[str, Any] = {
        "schema_version": "task279-source-inventory/1",
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source_revision": config.source_revision,
        "object_count": len(objects),
        "source_bytes": sum(item["size_bytes"] for item in objects),
        "objects": objects,
    }
    inventory["source_inventory_sha256"] = canonical_sha256(inventory)
    write_new(args.output.resolve(), inventory)
    print(json.dumps(inventory, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
