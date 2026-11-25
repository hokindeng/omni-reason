#!/usr/bin/env python3
"""Inventory existing v3.1 core extras without downloading video payloads."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.raw_contract import validate_quality_record  # noqa: E402
from pipeline.reference_contract import (  # noqa: E402
    resolve_embodiment,
    validate_reference_bundle,
)


class ExtraInventoryError(RuntimeError):
    """An existing object cannot be reused as an immutable Raw sample."""


EXPECTED_FILENAMES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_directory(source_path: str) -> str:
    pure = PurePosixPath(source_path)
    try:
        marker = pure.parts.index("sequence_shards")
        return pure.parts[marker + 1]
    except (ValueError, IndexError) as error:
        raise ExtraInventoryError(
            f"source path lacks a target directory: {source_path}"
        ) from error


def embodiment_id(record: dict[str, Any]) -> str:
    scope = str(record.get("replacement_scope") or "")
    source_path = str(record.get("source_path") or "")
    return str(
        resolve_embodiment(
            scope,
            str(record.get("target_name") or ""),
            source_path=source_path,
        )["id"]
    )


def reference_ids(root: Path) -> set[str]:
    ids: set[str] = set()
    for manifest_path in sorted(root.glob("*/*/embodiment.json")):
        candidate = manifest_path.parent.relative_to(root).as_posix()
        validate_reference_bundle(manifest_path.parent, candidate)
        ids.add(candidate)
    if len(ids) != 19:
        raise ExtraInventoryError(f"expected 19 Reference bundles, found {len(ids)}")
    return ids


def verify_extra(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    scope: str,
    sample_id: str,
    keys: dict[str, dict[str, Any]],
    reference_complete_ids: set[str],
) -> dict[str, Any]:
    sample_prefix = f"{prefix}{scope}/{sample_id}/"
    versions = client.list_object_versions(Bucket=bucket, Prefix=sample_prefix)
    version_rows = versions.get("Versions", [])
    delete_markers = versions.get("DeleteMarkers", [])
    if delete_markers or len(version_rows) != 4:
        raise ExtraInventoryError(
            f"extra sample version topology differs: {sample_id}: "
            f"versions={len(version_rows)} deletes={len(delete_markers)}"
        )
    by_key = {str(item["Key"]): item for item in version_rows}
    if set(by_key) != {item["Key"] for item in keys.values()}:
        raise ExtraInventoryError(f"extra sample version keys differ: {sample_id}")
    if any(not item.get("IsLatest") for item in version_rows):
        raise ExtraInventoryError(f"extra sample has a non-latest sole version: {sample_id}")

    uploads: list[dict[str, Any]] = []
    metadata_payload: bytes | None = None
    for filename in sorted(EXPECTED_FILENAMES):
        key = str(keys[filename]["Key"])
        version_id = str(by_key[key]["VersionId"])
        head = client.head_object(
            Bucket=bucket,
            Key=key,
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        digest = str(head.get("Metadata", {}).get("sha256") or "")
        if len(digest) != 64:
            raise ExtraInventoryError(f"extra object lacks SHA-256 metadata: {key}")
        checksum = str(head.get("ChecksumSHA256") or "")
        expected_checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
        if checksum != expected_checksum:
            raise ExtraInventoryError(f"extra object S3 checksum differs: {key}")
        if head.get("ServerSideEncryption") != "AES256":
            raise ExtraInventoryError(f"extra object encryption differs: {key}")
        tags_response = client.get_object_tagging(
            Bucket=bucket, Key=key, VersionId=version_id
        )
        tags = {
            str(item["Key"]): str(item["Value"])
            for item in tags_response.get("TagSet", [])
        }
        if tags.get("Owner") != "task-owner" or tags.get("Task") != "Task_320":
            raise ExtraInventoryError(f"extra object ownership tags differ: {key}")
        if filename == "metadata.json":
            response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
            metadata_payload = response["Body"].read()
            if sha256_bytes(metadata_payload) != digest:
                raise ExtraInventoryError(f"extra metadata payload SHA differs: {key}")
        uploads.append(
            {
                "key": key,
                "status": "already-present-verified",
                "version_id": version_id,
                "bytes": int(head["ContentLength"]),
                "sha256": digest,
            }
        )
    if metadata_payload is None:
        raise ExtraInventoryError(f"extra metadata is absent: {sample_id}")
    record = json.loads(metadata_payload.decode("utf-8"))
    if record.get("sample_id") != sample_id or record.get("replacement_scope") != scope:
        raise ExtraInventoryError(f"extra metadata identity differs: {sample_id}")
    validate_quality_record(record)
    candidate_id = embodiment_id(record)
    record["embodiment_id"] = candidate_id
    record["pool_prefix"] = sample_prefix.rstrip("/")
    record["uploads"] = uploads
    record["reference_complete"] = candidate_id in reference_complete_ids
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--v31-final", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite extras inventory: {output}")
    if not args.prefix.endswith("/"):
        raise ExtraInventoryError("core prefix must end with /")

    import boto3

    client = boto3.client("s3", region_name=args.region)
    selected_manifest = json.loads(args.v31_final.read_text(encoding="utf-8"))
    selected_ids = {
        str(sample["sample_id"]) for sample in selected_manifest["samples"]
    }
    refs = reference_ids(args.reference_root.resolve())
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    object_count = 0
    object_bytes = 0
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=args.bucket, Prefix=args.prefix):
        for item in page.get("Contents", []):
            key = str(item["Key"])
            relative = PurePosixPath(key.removeprefix(args.prefix))
            if len(relative.parts) != 3:
                raise ExtraInventoryError(f"unexpected core key shape: {key}")
            scope, sample_id, filename = relative.parts
            if scope not in {"hand-only", "hand-arm"} or filename not in EXPECTED_FILENAMES:
                raise ExtraInventoryError(f"unexpected core object identity: {key}")
            group = grouped.setdefault((scope, sample_id), {})
            if filename in group:
                raise ExtraInventoryError(f"duplicate current core key: {key}")
            group[filename] = item
            object_count += 1
            object_bytes += int(item["Size"])
    if object_count != 40740 or len(grouped) != 10185:
        raise ExtraInventoryError(
            f"v3.1 current inventory differs: objects={object_count}, samples={len(grouped)}"
        )
    malformed = [
        f"{scope}/{sample_id}"
        for (scope, sample_id), keys in grouped.items()
        if set(keys) != EXPECTED_FILENAMES
    ]
    if malformed:
        raise ExtraInventoryError(f"incomplete current sample groups: {malformed[:10]}")
    extra_groups = [
        (scope, sample_id, keys)
        for (scope, sample_id), keys in sorted(grouped.items())
        if sample_id not in selected_ids
    ]
    if len(extra_groups) != 185:
        raise ExtraInventoryError(f"v3.1 extra sample count differs: {len(extra_groups)}")

    extras: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                verify_extra,
                client,
                bucket=args.bucket,
                prefix=args.prefix,
                scope=scope,
                sample_id=sample_id,
                keys=keys,
                reference_complete_ids=refs,
            ): sample_id
            for scope, sample_id, keys in extra_groups
        }
        for future in as_completed(futures):
            try:
                extras.append(future.result())
            except Exception as error:
                raise ExtraInventoryError(
                    f"extra verification failed: {futures[future]}: {error}"
                ) from error
    extras.sort(key=lambda item: str(item["sample_id"]))
    inventory = {
        "schema_version": "task320-v31-core-extra-inventory/1",
        "task": "Task_320",
        "bucket": args.bucket,
        "prefix": args.prefix,
        "source_revision": selected_manifest["source_revision"],
        "v31_final_sha256": sha256_path(args.v31_final),
        "current_object_count": object_count,
        "current_object_bytes": object_bytes,
        "current_sample_count": len(grouped),
        "selected_sample_count": len(selected_ids),
        "extra_sample_count": len(extras),
        "reference_complete_extra_count": sum(
            bool(item["reference_complete"]) for item in extras
        ),
        "extra_samples": extras,
        "video_payload_downloaded": False,
        "status": "VERIFIED_CURRENT_SINGLE_VERSION_EXTRAS",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: inventory[key]
                for key in (
                    "current_object_count",
                    "current_object_bytes",
                    "current_sample_count",
                    "selected_sample_count",
                    "extra_sample_count",
                    "reference_complete_extra_count",
                    "video_payload_downloaded",
                    "status",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
