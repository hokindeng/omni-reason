#!/usr/bin/env python3
"""Create-only publish and exact-VersionId readback for Task 7 Validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import sha256_file  # noqa: E402
from scripts.generate import OUTPUT_FILES, validate_destination_prefix  # noqa: E402
from src.config import AUDIT_SCHEMA, TASK_ID, TASK_NAME  # noqa: E402
from src.source import parse_s3_uri  # noqa: E402


def _not_found(error: Exception) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") in {
        "404", "NoSuchKey", "NotFound"
    }


def stream_sha256(body: Any) -> str:
    value = hashlib.sha256()
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        value.update(chunk)
    return value.hexdigest()


def head_if_exists(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except Exception as error:
        if _not_found(error):
            return None
        raise


def expected_files(source_root: Path, audit: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for sample in audit["samples"]:
        sample_root = source_root / sample["sample_id"]
        for record in sample["objects"]:
            relative = record["relative"]
            path = source_root / relative
            if not path.is_file() or path.stat().st_size != record["bytes"]:
                raise ValueError(f"local Validation object differs: {relative}")
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"local Validation SHA-256 differs: {relative}")
            rows.append({**record, "path": path})
        if {item["relative"].split("/", 1)[1] for item in sample["objects"]} != set(OUTPUT_FILES):
            raise ValueError(f"sample payload inventory differs: {sample_root.name}")
    if len(rows) != audit["payload_object_count"]:
        raise ValueError("local Validation object count differs from audit")
    return sorted(rows, key=lambda row: row["relative"])


def validate_audit(audit: dict[str, Any], generation_run_id: str) -> None:
    if audit.get("schema_version") != AUDIT_SCHEMA or audit.get("status") != "PASS":
        raise ValueError("Task 7 Validation audit is not PASS")
    if audit.get("task") != f"{TASK_ID}_{TASK_NAME}":
        raise ValueError("Task 7 Validation audit identity differs")
    if audit.get("generation_run_id") != generation_run_id:
        raise ValueError("Task 7 Validation run identity differs")
    if (audit.get("sample_count"), audit.get("payload_object_count")) != (8, 40):
        raise ValueError("Task 7 Validation counts differ")


def verify_object(
    client: Any, *, bucket: str, key: str, expected: dict[str, Any], head: dict[str, Any]
) -> dict[str, Any]:
    if (
        int(head["ContentLength"]) != expected["bytes"]
        or head.get("Metadata", {}).get("sha256") != expected["sha256"]
        or not head.get("VersionId")
        or not head.get("ChecksumSHA256")
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise RuntimeError(f"S3 head identity differs: {key}")
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=head["VersionId"], ChecksumMode="ENABLED"
    )
    if response.get("VersionId") != head["VersionId"] or stream_sha256(response["Body"]) != expected["sha256"]:
        raise RuntimeError(f"S3 exact-VersionId readback differs: {key}")
    tags = client.get_object_tagging(Bucket=bucket, Key=key, VersionId=head["VersionId"])
    observed_tags = {item["Key"]: item["Value"] for item in tags["TagSet"]}
    if observed_tags.get("Owner") != "task-owner" or observed_tags.get("Task") != TASK_ID:
        raise RuntimeError(f"S3 object tags differ: {key}")
    return {
        "relative": expected["relative"],
        "bytes": expected["bytes"],
        "sha256": expected["sha256"],
        "etag": head["ETag"],
        "checksum_sha256": head["ChecksumSHA256"],
        "version_id": head["VersionId"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--destination-prefix", required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.apply:
        raise SystemExit("refusing to instantiate S3 client without --apply")
    validate_destination_prefix(args.destination_prefix)
    if f"/runs/{args.generation_run_id}/gate-b/" not in args.destination_prefix:
        raise ValueError("destination prefix does not contain the declared generation run ID")
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    validate_audit(audit, args.generation_run_id)
    expected = expected_files(args.source_root, audit)

    import boto3
    client = boto3.client("s3", region_name=args.region)
    bucket, prefix = parse_s3_uri(args.destination_prefix)
    if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise RuntimeError("Validation bucket versioning must be enabled")
    existing = {
        row["relative"]: head
        for row in expected
        if (head := head_if_exists(client, bucket, f"{prefix}/{row['relative']}"))
    }
    if existing and set(existing) != {row["relative"] for row in expected}:
        raise FileExistsError("partial Validation run cannot resume; abandon the prefix")
    resumed = bool(existing)
    if not resumed:
        for row in expected:
            relative, path = row["relative"], row["path"]
            content_type = mimetypes.guess_type(relative)[0] or "application/octet-stream"
            if relative.endswith("metadata.json"):
                content_type = "application/json"
            elif relative.endswith("prompt.txt"):
                content_type = "text/plain; charset=utf-8"
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=f"{prefix}/{relative}",
                    Body=body,
                    ContentType=content_type,
                    Metadata={"sha256": row["sha256"], "generation-run-id": args.generation_run_id},
                    ChecksumAlgorithm="SHA256",
                    ServerSideEncryption="AES256",
                    Tagging=urlencode({"Owner": "task-owner", "Task": TASK_ID}),
                    IfNoneMatch="*",
                )
    records = []
    for row in expected:
        key = f"{prefix}/{row['relative']}"
        head = head_if_exists(client, bucket, key)
        if head is None:
            raise RuntimeError(f"published object is missing: {key}")
        records.append(verify_object(client, bucket=bucket, key=key, expected=row, head=head))
    receipt = {
        "schema_version": "rv2v-task7-s3-readback/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "generation_run_id": args.generation_run_id,
        "destination_prefix": args.destination_prefix,
        "sample_count": audit["sample_count"],
        "core_object_count": audit["core_object_count"],
        "reference_object_count": audit["reference_object_count"],
        "payload_object_count": len(records),
        "payload_bytes": sum(row["bytes"] for row in records),
        "resumed": resumed,
        "objects": records,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "objects"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
