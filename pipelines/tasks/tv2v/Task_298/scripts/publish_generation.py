#!/usr/bin/env python3
"""Publish audited Task 298 payloads create-only and verify exact S3 versions."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError


BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
TASK_ID = "Task_298"
TASK_NAME = "droid_language_conditioned_robot_task_completion"
TASK = f"{TASK_ID}_{TASK_NAME}"
FINAL_PREFIX = f"final/taxonomy/{TASK}/"
VALIDATION_PREFIX = f"validation/{TASK}/runs/"
SAMPLE_PATTERN = re.compile(rf"{TASK}_[0-9]{{9}}/(input_video\.mp4|target_video\.mp4|prompt\.txt|metadata\.json)")


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_stream(body: Any) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_head(s3: Any, key: str) -> dict[str, Any] | None:
    try:
        return s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = error.response.get("Error", {}).get("Code")
        if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def validate_prefix(prefix: str, stage: str, run_id: str) -> None:
    if prefix.startswith("s3://"):
        raise ValueError("prefix must be a bucket-relative key prefix")
    if not prefix.endswith("/") or ".." in Path(prefix).parts:
        raise ValueError("output_prefix_invalid")
    if stage == "gate-b":
        expected = f"{VALIDATION_PREFIX}{run_id}/gate-b/"
    else:
        expected = FINAL_PREFIX
    if prefix != expected:
        raise ValueError(f"output_prefix_not_canonical:{expected}")


def list_current_keys(s3: Any, prefix: str) -> set[str]:
    keys: set[str] = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        keys.update(item["Key"] for item in page.get("Contents", []))
    return keys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("gate-b", "gate-c"), required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output-inventory", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(f"refusing to overwrite receipt: {args.receipt}")
    if not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id):
        raise ValueError("generation_run_id_invalid")
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("pipeline_commit_invalid")
    validate_prefix(args.output_prefix, args.stage, args.generation_run_id)

    inventory = json.loads(args.output_inventory.read_text(encoding="utf-8"))
    objects = inventory.get("objects")
    if (
        inventory.get("schema") != "tv2v-output-inventory/1"
        or inventory.get("task_id") != TASK_ID
        or inventory.get("pipeline_commit") != args.pipeline_commit
        or not isinstance(objects, list)
        or len(objects) != inventory.get("payload_object_count")
        or len(objects) != 4 * int(inventory.get("sample_count", -1))
        or sum(int(item["bytes"]) for item in objects) != inventory.get("payload_bytes")
    ):
        raise ValueError("output_inventory_invalid")
    paths = [item["path"] for item in objects]
    if len(paths) != len(set(paths)) or any(not SAMPLE_PATTERN.fullmatch(path) for path in paths):
        raise ValueError("output_inventory_paths_invalid")
    expected_keys = {args.output_prefix + path for path in paths}

    s3 = boto3.client("s3", region_name=REGION)
    before_keys = list_current_keys(s3, args.output_prefix)
    unexpected_before = before_keys - expected_keys
    if unexpected_before:
        raise RuntimeError(f"unexpected_current_output_keys:{len(unexpected_before)}")

    published: list[dict[str, Any]] = []
    created = 0
    resumed = 0
    for item in objects:
        path = args.output_root / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"local_payload_size_mismatch:{item['path']}")
        local_sha = sha256_file(path)
        if local_sha != item["sha256"]:
            raise RuntimeError(f"local_payload_sha256_mismatch:{item['path']}")
        key = args.output_prefix + item["path"]
        head = current_head(s3, key)
        if head is None:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            with path.open("rb") as handle:
                response = s3.put_object(
                    Bucket=BUCKET,
                    Key=key,
                    Body=handle,
                    ContentType=content_type,
                    IfNoneMatch="*",
                    Metadata={
                        "sha256": item["sha256"],
                        "pipeline-commit": args.pipeline_commit,
                        "generation-run-id": args.generation_run_id,
                    },
                    ServerSideEncryption="AES256",
                    Tagging=f"Owner=task-owner&Task={TASK_ID}&Role={args.stage}-payload",
                )
            version_id = response.get("VersionId")
            created += 1
        else:
            version_id = head.get("VersionId")
            metadata = head.get("Metadata", {})
            if (
                int(head.get("ContentLength", -1)) != item["bytes"]
                or metadata.get("sha256") != item["sha256"]
                or metadata.get("pipeline-commit") != args.pipeline_commit
                or metadata.get("generation-run-id") != args.generation_run_id
            ):
                raise RuntimeError(f"refusing_divergent_resume:{key}")
            resumed += 1
        if not version_id:
            raise RuntimeError(f"s3_version_id_missing:{key}")
        observed = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
        observed_sha, observed_bytes = sha256_stream(observed["Body"])
        if (
            observed_sha != item["sha256"]
            or observed_bytes != item["bytes"]
            or observed.get("ServerSideEncryption") != "AES256"
        ):
            raise RuntimeError(f"exact_version_readback_mismatch:{key}")
        tags = {
            tag["Key"]: tag["Value"]
            for tag in s3.get_object_tagging(
                Bucket=BUCKET, Key=key, VersionId=version_id
            )["TagSet"]
        }
        expected_tags = {
            "Owner": "task-owner",
            "Task": TASK_ID,
            "Role": f"{args.stage}-payload",
        }
        if tags != expected_tags:
            raise RuntimeError(f"exact_version_tags_mismatch:{key}")
        published.append(
            {
                **item,
                "key": key,
                "uri": f"s3://{BUCKET}/{key}?versionId={version_id}",
                "version_id": version_id,
                "etag": observed["ETag"].strip('"'),
                "server_side_encryption": observed.get("ServerSideEncryption"),
                "tags": tags,
            }
        )

    after_keys = list_current_keys(s3, args.output_prefix)
    if after_keys != expected_keys:
        raise RuntimeError("final_current_output_inventory_mismatch")
    receipt = {
        "schema": "task298-s3-readback/2",
        "stage": args.stage,
        "pipeline_commit": args.pipeline_commit,
        "generation_run_id": args.generation_run_id,
        "s3_prefix": f"s3://{BUCKET}/{args.output_prefix}",
        "sample_count": inventory["sample_count"],
        "payload_object_count": len(published),
        "payload_bytes": sum(item["bytes"] for item in published),
        "newly_published": created,
        "resume_skipped": resumed,
        "objects": published,
        "status": "PASS",
    }
    payload = canonical_bytes(receipt)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_bytes(payload)
    print(
        json.dumps(
            {
                "status": "PASS",
                "newly_published": created,
                "resume_skipped": resumed,
                "payload_object_count": len(published),
                "payload_bytes": receipt["payload_bytes"],
                "receipt_sha256": hashlib.sha256(payload).hexdigest(),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
