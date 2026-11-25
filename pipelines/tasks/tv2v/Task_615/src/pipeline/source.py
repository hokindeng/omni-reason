"""Exact local/S3 Raw source identity helpers for Task 615."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .config import (
    OWNER_GITHUB,
    RAW_PREFIX,
    SOURCE_OBJECT_KEYS,
    SOURCE_OBJECTS,
    TASK_ID,
)

LOCAL_SCHEMA = "task-615-source-inventory/1"
S3_RECEIPT_SCHEMA = "task-615-s3-head-receipt/1"


class SourceError(RuntimeError):
    pass


def canonical_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_create_only(path: Path, value: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _unsigned_inventory(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: item for key, item in value.items() if key != "source_inventory_sha256"
    }


def validate_source_inventory(
    value: dict[str, Any], *, require_immutable_s3: bool
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SourceError("source inventory must be an object")
    expected_state = "immutable-s3" if require_immutable_s3 else value.get("state")
    if (
        value.get("schema_version") != LOCAL_SCHEMA
        or expected_state not in {"local-prestage", "immutable-s3"}
        or value.get("state") != expected_state
        or value.get("task") != TASK_ID
        or value.get("raw_s3_prefix") != RAW_PREFIX
        or value.get("object_count") != len(SOURCE_OBJECT_KEYS)
        or value.get("source_inventory_sha256")
        != canonical_sha256(_unsigned_inventory(value))
    ):
        raise SourceError("source inventory contract differs")
    rows = value.get("objects")
    if not isinstance(rows, list) or [row.get("key") for row in rows] != list(
        SOURCE_OBJECT_KEYS
    ):
        raise SourceError("source inventory object order differs")
    if value.get("total_bytes") != sum(
        SOURCE_OBJECTS[key]["bytes"] for key in SOURCE_OBJECT_KEYS
    ):
        raise SourceError("source inventory total bytes differ")
    for row in rows:
        expected = SOURCE_OBJECTS[row["key"]]
        if (
            row.get("size_bytes") != expected["bytes"]
            or row.get("sha256") != expected["sha256"]
        ):
            raise SourceError(f"source identity differs: {row['key']}")
        if require_immutable_s3 and (
            not row.get("version_id")
            or not row.get("etag")
            or row.get("server_side_encryption") != "AES256"
            or row.get("owner_tag") != OWNER_GITHUB
        ):
            raise SourceError(f"immutable S3 identity is incomplete: {row['key']}")
    return value


def build_source_inventory(
    raw_root: Path, s3_head_receipt: dict[str, Any] | None = None
) -> dict[str, Any]:
    root = Path(raw_root).resolve()
    local = []
    for key in SOURCE_OBJECT_KEYS:
        path = root / key
        expected = SOURCE_OBJECTS[key]
        if not path.is_file() or path.is_symlink():
            raise SourceError(f"required Raw object is missing or unsafe: {key}")
        size = path.stat().st_size
        if size != expected["bytes"]:
            raise SourceError(f"Raw object size differs: {key}")
        digest = sha256_file(path)
        if digest != expected["sha256"]:
            raise SourceError(f"Raw object SHA-256 differs: {key}")
        local.append({"key": key, "size_bytes": size, "sha256": digest})

    receipt_by_key: dict[str, dict[str, Any]] = {}
    state = "local-prestage"
    if s3_head_receipt is not None:
        if (
            s3_head_receipt.get("schema_version") != S3_RECEIPT_SCHEMA
            or s3_head_receipt.get("raw_s3_prefix") != RAW_PREFIX
            or s3_head_receipt.get("object_count") != len(SOURCE_OBJECT_KEYS)
        ):
            raise SourceError("S3 HEAD receipt contract differs")
        receipt_rows = s3_head_receipt.get("objects")
        if not isinstance(receipt_rows, list) or [
            row.get("key") for row in receipt_rows
        ] != list(SOURCE_OBJECT_KEYS):
            raise SourceError("S3 HEAD receipt object order differs")
        receipt_by_key = {row["key"]: row for row in receipt_rows}
        state = "immutable-s3"

    objects = []
    for row in local:
        remote = receipt_by_key.get(row["key"])
        if remote is not None and (
            remote.get("size_bytes") != row["size_bytes"]
            or remote.get("sha256") != row["sha256"]
            or not remote.get("version_id")
            or not remote.get("etag")
            or remote.get("server_side_encryption") != "AES256"
            or remote.get("owner_tag") != OWNER_GITHUB
        ):
            raise SourceError(f"S3 identity differs from local source: {row['key']}")
        objects.append(
            {
                **row,
                "version_id": remote.get("version_id") if remote else None,
                "etag": remote.get("etag") if remote else None,
                "checksum_sha256": remote.get("checksum_sha256") if remote else None,
                "server_side_encryption": (
                    remote.get("server_side_encryption") if remote else None
                ),
                "owner_tag": remote.get("owner_tag") if remote else None,
            }
        )
    payload = {
        "schema_version": LOCAL_SCHEMA,
        "state": state,
        "task": TASK_ID,
        "raw_s3_prefix": RAW_PREFIX,
        "object_count": len(objects),
        "total_bytes": sum(row["size_bytes"] for row in objects),
        "objects": objects,
    }
    payload["source_inventory_sha256"] = canonical_sha256(payload)
    return validate_source_inventory(
        payload, require_immutable_s3=state == "immutable-s3"
    )
