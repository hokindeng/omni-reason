#!/usr/bin/env python3
"""Create-only publisher and exact-VersionId readback for Task 261 Gate B."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline import load_selection, sha256_file, task261_sample_id  # noqa: E402

PAYLOAD_RELATIVE = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "reference/first_frame.png",
    "metadata.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def registered_prefix(generation_run_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", generation_run_id):
        raise ValueError("generation run ID must be a lowercase SHA-256 digest")
    return (
        "s3://__OMNI_RV2V_BUCKET__/validation/"
        "Task_261_masked_visual_action_conditioned_video_generation/"
        f"runs/{generation_run_id}/gate-b/"
    )


def parse_prefix(uri: str, generation_run_id: str) -> tuple[str, str]:
    expected = registered_prefix(generation_run_id)
    if uri != expected:
        raise ValueError(
            "destination must equal the canonical generation-run-bound "
            "Task 261 Gate B prefix"
        )
    without = uri[len("s3://") :]
    bucket, prefix = without.split("/", 1)
    return bucket, prefix.rstrip("/") + "/"


def digest_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def expected_inventory(
    source_root: Path, selection_manifest: Path, pipeline_commit: str
) -> list[dict[str, Any]]:
    selected = load_selection(selection_manifest)
    inventory = []
    for item in selected:
        sample_id = task261_sample_id(item["source_id"])
        root = source_root / sample_id
        for relative in PAYLOAD_RELATIVE:
            path = root / relative
            if not path.is_file() or path.stat().st_size <= 0:
                raise ValueError(f"missing payload: {path}")
            content_type = {
                ".mp4": "video/mp4",
                ".txt": "text/plain; charset=utf-8",
                ".png": "image/png",
                ".json": "application/json",
            }[path.suffix]
            inventory.append(
                {
                    "sample_id": sample_id,
                    "relative": relative,
                    "path": path,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "content_type": content_type,
                }
            )
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        if metadata["pipeline"]["commit"] != pipeline_commit:
            raise ValueError(f"sample commit differs: {sample_id}")
    return inventory


def read_current(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except Exception as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    body = response["Body"].read()
    return {
        "bytes": len(body),
        "sha256": digest_bytes(body),
        "version_id": response["VersionId"],
        "etag": response["ETag"].strip('"'),
        "server_side_encryption": response.get("ServerSideEncryption"),
    }


def main() -> int:
    args = parse_args()
    bucket, prefix = parse_prefix(args.prefix, args.generation_run_id)
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    if (
        audit.get("status") != "PASS"
        or audit.get("sample_count") != 8
        or audit.get("pipeline_commit") != args.pipeline_commit
    ):
        raise ValueError("audit report is not the exact eight-sample PASS")
    inventory = expected_inventory(
        args.source_root, args.selection_manifest, args.pipeline_commit
    )
    if len(inventory) != 40:
        raise ValueError("formal Gate B must contain exactly 40 payload objects")

    import boto3

    client = boto3.client("s3", region_name=args.region)
    versioning = client.get_bucket_versioning(Bucket=bucket).get("Status")
    if versioning != "Enabled":
        raise ValueError("destination bucket versioning is not Enabled")

    tags = urllib.parse.urlencode({"Owner": "task-owner", "Task": "Task_261"})
    records = []
    for item in inventory:
        key = f"{prefix}{item['sample_id']}/{item['relative']}"
        observed = read_current(client, bucket, key)
        if observed is None:
            if not args.apply:
                records.append(
                    {
                        "key": key,
                        "bytes": item["bytes"],
                        "sha256": item["sha256"],
                        "version_id": None,
                        "etag": None,
                        "status": "would-create",
                    }
                )
                continue
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=item["path"].read_bytes(),
                ContentType=item["content_type"],
                ServerSideEncryption="AES256",
                Tagging=tags,
                IfNoneMatch="*",
            )
            observed = read_current(client, bucket, key)
            status = "created"
        else:
            status = "resumed"
        if observed["bytes"] != item["bytes"] or observed["sha256"] != item["sha256"]:
            raise RuntimeError(f"destination collision: s3://{bucket}/{key}")
        if observed["server_side_encryption"] != "AES256":
            raise RuntimeError(f"destination encryption differs: {key}")
        tagset = client.get_object_tagging(
            Bucket=bucket, Key=key, VersionId=observed["version_id"]
        )["TagSet"]
        if {tag["Key"]: tag["Value"] for tag in tagset} != {
            "Owner": "task-owner", "Task": "Task_261"
        }:
            raise RuntimeError(f"destination tags differ: {key}")
        records.append(
            {
                "key": key,
                "bytes": observed["bytes"],
                "sha256": observed["sha256"],
                "version_id": observed["version_id"],
                "etag": observed["etag"],
                "status": status,
            }
        )

    listed = client.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
    expected_keys = {record["key"] for record in records}
    if args.apply and {item["Key"] for item in listed} != expected_keys:
        raise RuntimeError("destination prefix inventory differs after publication")

    receipt = {
        "schema": "task261-gate-b-s3-readback/1",
        "registered_prefix": args.prefix,
        "generation_run_id": args.generation_run_id,
        "pipeline_commit": args.pipeline_commit,
        "sample_count": 8,
        "core_object_count": 32,
        "reference_object_count": 8,
        "payload_object_count": 40,
        "payload_bytes": sum(record["bytes"] for record in records),
        "records": records,
        "status": "PASS" if args.apply else "PREFLIGHT",
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: receipt[k] for k in (
        "schema", "registered_prefix", "sample_count", "payload_object_count",
        "payload_bytes", "status"
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
