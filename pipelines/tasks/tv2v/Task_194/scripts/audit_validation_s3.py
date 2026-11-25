#!/usr/bin/env python3
"""Full-readback and version-audit Task 194 Validation payloads on S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT, validate_metadata  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import EXPECTED_FILES  # noqa: E402
from src.pipeline.source import canonical_json_bytes, s3_client  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--generation-audit", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def stream_sha256(body: Any) -> tuple[int, str, bytes]:
    digest = hashlib.sha256()
    size = 0
    retained = bytearray()
    for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
        digest.update(block)
        size += len(block)
        retained.extend(block)
    return size, digest.hexdigest(), bytes(retained)


def list_payload_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix.rstrip("/") + "/"
    ):
        for item in page.get("Contents", []):
            key = str(item["Key"])
            relative = key.removeprefix(prefix.rstrip("/") + "/")
            parts = relative.split("/")
            if len(parts) == 2 and parts[1] in EXPECTED_FILES:
                keys.append(key)
    return sorted(keys)


def list_payload_versions(
    client: Any, bucket: str, prefix: str, payload_keys: set[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    versions: list[dict[str, Any]] = []
    delete_markers: list[dict[str, Any]] = []
    for page in client.get_paginator("list_object_versions").paginate(
        Bucket=bucket, Prefix=prefix.rstrip("/") + "/"
    ):
        for item in page.get("Versions", []):
            if item["Key"] in payload_keys:
                versions.append(
                    {
                        "key": item["Key"],
                        "version_id": item["VersionId"],
                        "is_latest": bool(item["IsLatest"]),
                        "bytes": int(item["Size"]),
                        "etag": str(item["ETag"]).strip('"'),
                    }
                )
        for item in page.get("DeleteMarkers", []):
            if item["Key"] in payload_keys:
                delete_markers.append(
                    {
                        "key": item["Key"],
                        "version_id": item["VersionId"],
                        "is_latest": bool(item["IsLatest"]),
                    }
                )
    versions.sort(key=lambda item: (item["key"], item["version_id"]))
    delete_markers.sort(key=lambda item: (item["key"], item["version_id"]))
    return versions, delete_markers


def main() -> int:
    args = parse_args()
    if not FULL_COMMIT.fullmatch(args.expected_commit):
        raise SystemExit("--expected-commit must be a full lowercase 40-character SHA")
    generation = json.loads(args.generation_audit.read_text(encoding="utf-8"))
    if generation.get("pipeline_commit") != args.expected_commit:
        raise SystemExit("generation audit commit differs from expected commit")
    if generation.get("failure_count") != 0:
        raise SystemExit("generation audit contains failures")
    expected_ids = sorted(item["sample_id"] for item in generation.get("results", []))
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise SystemExit("generation audit sample IDs are empty or duplicated")
    client = s3_client(args.profile, args.region)
    keys = list_payload_keys(client, args.bucket, args.prefix)
    by_sample: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        relative = key.removeprefix(args.prefix.rstrip("/") + "/")
        sample_id, filename = relative.split("/", 1)
        by_sample[sample_id].append(filename)
    if sorted(by_sample) != expected_ids:
        raise SystemExit("S3 payload sample IDs differ from generation audit")
    for sample_id, filenames in by_sample.items():
        if set(filenames) != EXPECTED_FILES or len(filenames) != 4:
            raise SystemExit(f"{sample_id} does not have the exact four-file set")

    records: list[dict[str, Any]] = []
    metadata_by_sample: dict[str, dict[str, Any]] = {}
    for key in keys:
        response = client.get_object(Bucket=args.bucket, Key=key)
        observed_bytes, observed_sha, payload = stream_sha256(response["Body"])
        declared_sha = response.get("Metadata", {}).get("sha256")
        if observed_bytes != int(response["ContentLength"]):
            raise SystemExit(f"full-readback byte count mismatch: {key}")
        if declared_sha != observed_sha:
            raise SystemExit(f"full-readback SHA metadata mismatch: {key}")
        relative = key.removeprefix(args.prefix.rstrip("/") + "/")
        sample_id, filename = relative.split("/", 1)
        if filename == "prompt.txt" and payload != DEFAULT_CONFIG.prompt.encode(
            "utf-8"
        ):
            raise SystemExit(f"Prompt bytes mismatch: {key}")
        if filename == "metadata.json":
            metadata = json.loads(payload)
            validate_metadata(
                metadata,
                sample_id=sample_id,
                expected_commit=args.expected_commit,
                require_1_2=True,
            )
            metadata_by_sample[sample_id] = metadata
        records.append(
            {
                "key": key,
                "sample_id": sample_id,
                "file": filename,
                "bytes": observed_bytes,
                "sha256": observed_sha,
                "version_id": response["VersionId"],
                "etag": str(response["ETag"]).strip('"'),
                "full_readback": "PASS",
            }
        )
    if sorted(metadata_by_sample) != expected_ids:
        raise SystemExit("not every S3 sample has validated Metadata 1.2")
    versions, delete_markers = list_payload_versions(
        client, args.bucket, args.prefix, set(keys)
    )
    if len(versions) != len(keys):
        raise SystemExit("Validation payload contains non-current object versions")
    if any(not item["is_latest"] for item in versions) or delete_markers:
        raise SystemExit(
            "Validation payload contains non-latest versions or delete markers"
        )
    version_by_key = {item["key"]: item["version_id"] for item in versions}
    if any(record["version_id"] != version_by_key[record["key"]] for record in records):
        raise SystemExit("full-readback VersionId differs from version inventory")
    records.sort(key=lambda item: item["key"])
    value = {
        "schema_version": "task194-validation-s3-audit/1",
        "status": "PASS",
        "bucket": args.bucket,
        "prefix": args.prefix.rstrip("/") + "/",
        "pipeline_commit": args.expected_commit,
        "sample_count": len(expected_ids),
        "payload_object_count": len(records),
        "payload_bytes": sum(item["bytes"] for item in records),
        "noncurrent_version_count": 0,
        "delete_marker_count": 0,
        "checks": {
            "exact_sample_ids": "PASS",
            "exact_four_file_sets": "PASS",
            "full_object_sha256_readback": "PASS",
            "current_version_identity": "PASS",
            "metadata_contract_1_2": "PASS",
            "prompt_exact_no_newline": "PASS",
        },
        "objects": records,
    }
    value["inventory_digest"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json_bytes(value))
    print(
        json.dumps(
            {
                "status": "PASS",
                "sample_count": value["sample_count"],
                "payload_object_count": value["payload_object_count"],
                "payload_bytes": value["payload_bytes"],
                "inventory_digest": value["inventory_digest"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
