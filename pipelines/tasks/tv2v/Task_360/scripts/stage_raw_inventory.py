#!/usr/bin/env python3
"""Build and optionally publish the create-only Task 360 Raw inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import timezone
from pathlib import Path
from typing import Any

import boto3
from botocore import UNSIGNED
from botocore.client import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    PIPELINE_NAME,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_ARCHIVE_URI,
    SOURCE_DATASET,
    SOURCE_LICENSE,
    TASK_ID,
    TASK_NAME,
)

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = f"raw/taxonomy/{PIPELINE_NAME}"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def public_head() -> dict[str, Any]:
    bucket = "spacenet-dataset"
    key = "spacenet/SN7_buildings/tarballs/SN7_buildings_train.tar.gz"
    client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    head = client.head_object(Bucket=bucket, Key=key)
    return {
        "uri": SOURCE_ARCHIVE_URI,
        "bytes": head["ContentLength"],
        "etag": head["ETag"].strip('"'),
        "last_modified": head["LastModified"].astimezone(timezone.utc).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--inventory-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-digest")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    if args.archive.stat().st_size != SOURCE_ARCHIVE_BYTES:
        raise ValueError("official archive byte size mismatch")
    archive_sha256 = sha256_file(args.archive)
    if archive_sha256 != SOURCE_ARCHIVE_SHA256:
        raise ValueError("official archive SHA-256 mismatch")
    audit = json.loads(args.source_audit.read_text())
    if (
        audit.get("aoi_count") != 60
        or audit.get("monthly_image_count") != 1423
        or not audit.get("all_aoi_have_candidate")
    ):
        raise ValueError("source audit does not match frozen complete census")
    audit_bytes = canonical_bytes(audit)
    upstream = public_head()
    if upstream["bytes"] != SOURCE_ARCHIVE_BYTES:
        raise ValueError("public S3 object size drifted")

    inventory = {
        "schema_version": "task-360-source-inventory/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "dataset": SOURCE_DATASET,
        "license": SOURCE_LICENSE,
        "archive": {
            **upstream,
            "sha256": archive_sha256,
        },
        "extraction": {
            "aoi_count": audit["aoi_count"],
            "monthly_image_count": audit["monthly_image_count"],
            "candidate_count": audit["candidate_count"],
            "confirmed_construction_count": audit["confirmed_construction_count"],
            "confirmed_demolition_count": audit["confirmed_demolition_count"],
            "source_audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        },
        "pairing": {
            "input": "official images/*.tif in chronological AOI order",
            "target": (
                "deterministic overlays derived from official "
                "labels_match_pix/*.geojson persistent IDs and UDM_masks/*.tif"
            ),
            "model_generated": False,
        },
    }
    body = canonical_bytes(inventory)
    digest = hashlib.sha256(body).hexdigest()
    if args.expected_digest is not None and args.expected_digest != digest:
        raise ValueError("inventory digest differs from authorized plan")
    key = f"{RAW_PREFIX}/_SOURCE_INVENTORY.{digest}.json"
    uri = f"s3://{RAW_BUCKET}/{key}"
    args.inventory_output.parent.mkdir(parents=True, exist_ok=True)
    args.inventory_output.write_bytes(body)

    report: dict[str, Any] = {
        "schema_version": "task-360-raw-publication-report/1",
        "apply": args.apply,
        "inventory_sha256": digest,
        "inventory_uri": uri,
        "inventory_bytes": len(body),
        "status": "planned",
    }
    if args.apply:
        client = boto3.client("s3")
        version_id = None
        try:
            existing = client.head_object(Bucket=RAW_BUCKET, Key=key)
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code not in {"404", "NoSuchKey", "NotFound"}:
                raise
        else:
            version_id = existing.get("VersionId")
            if not version_id:
                raise ValueError("existing Raw inventory lacks VersionId")
            existing_body = client.get_object(
                Bucket=RAW_BUCKET, Key=key, VersionId=version_id
            )["Body"].read()
            if existing_body != body:
                raise ValueError("content-addressed Raw inventory collision")
            report["status"] = "skipped-valid-existing"

        if version_id is None:
            try:
                response = client.put_object(
                    Bucket=RAW_BUCKET,
                    Key=key,
                    Body=body,
                    ContentType="application/json",
                    Tagging="Owner=task-owner",
                    IfNoneMatch="*",
                    Metadata={"sha256": digest, "task": TASK_ID},
                )
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") != "PreconditionFailed":
                    raise
                raise ValueError(
                    "Raw inventory create-only race; rerun planning"
                ) from error
            version_id = response.get("VersionId")
            if not version_id:
                raise ValueError("Raw inventory write returned no VersionId")
            report["status"] = "created"

        readback = client.get_object(Bucket=RAW_BUCKET, Key=key, VersionId=version_id)[
            "Body"
        ].read()
        if hashlib.sha256(readback).hexdigest() != digest or readback != body:
            raise ValueError("exact-VersionId Raw inventory readback mismatch")
        tags = client.get_object_tagging(
            Bucket=RAW_BUCKET, Key=key, VersionId=version_id
        )["TagSet"]
        if {item["Key"]: item["Value"] for item in tags}.get("Owner") != "task-owner":
            raise ValueError("exact-VersionId Raw inventory Owner tag mismatch")
        report["version_id"] = version_id
        report["readback_sha256"] = hashlib.sha256(readback).hexdigest()

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
