#!/usr/bin/env python3
"""Audit the complete Task 194 Raw S3 object and version inventory."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import canonical_json_bytes, parse_s3_uri, s3_client  # noqa: E402


RAW_PREFIX = "raw/taxonomy/Task_194_tracking_error_correction_data-pipeline/"
EXPECTED_SEQUENCES = 7533
EXPECTED_PER_CHUNK = 2511
CHUNKS = ("TRAIN_0", "TRAIN_1", "TRAIN_2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--raw-prefix", default=RAW_PREFIX)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def list_current_objects(
    client: Any, bucket: str, prefix: str
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        for item in page.get("Contents", []):
            records.append(
                {
                    "key": str(item["Key"]),
                    "bytes": int(item["Size"]),
                    "etag": str(item["ETag"]).strip('"'),
                }
            )
    return sorted(records, key=lambda item: item["key"])


def list_versions(
    client: Any, bucket: str, prefix: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    versions: list[dict[str, Any]] = []
    delete_markers: list[dict[str, Any]] = []
    for page in client.get_paginator("list_object_versions").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        for item in page.get("Versions", []):
            versions.append(
                {
                    "key": str(item["Key"]),
                    "version_id": str(item["VersionId"]),
                    "is_latest": bool(item["IsLatest"]),
                    "bytes": int(item["Size"]),
                    "etag": str(item["ETag"]).strip('"'),
                }
            )
        for item in page.get("DeleteMarkers", []):
            delete_markers.append(
                {
                    "key": str(item["Key"]),
                    "version_id": str(item["VersionId"]),
                    "is_latest": bool(item["IsLatest"]),
                }
            )
    versions.sort(key=lambda item: (item["key"], item["version_id"]))
    delete_markers.sort(key=lambda item: (item["key"], item["version_id"]))
    return versions, delete_markers


def sequence_key_parts(prefix: str, key: str) -> tuple[str, str, str] | None:
    relative = key.removeprefix(prefix)
    match = re.fullmatch(
        r"(TRAIN_[012])/(zips|anno)/([^/]+)\.(zip|txt)", relative
    )
    if match:
        chunk, kind, sequence_id, extension = match.groups()
        if (kind, extension) not in {("zips", "zip"), ("anno", "txt")}:
            return None
        return chunk, sequence_id, kind
    match = re.fullmatch(r"(TRAIN_[012])/sequences/([^/]+)/source\.json", relative)
    if match:
        chunk, sequence_id = match.groups()
        return chunk, sequence_id, "descriptor"
    return None


def get_descriptor(
    client: Any, bucket: str, key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    response = client.get_object(Bucket=bucket, Key=key)
    payload = response["Body"].read()
    observed_sha = hashlib.sha256(payload).hexdigest()
    if response.get("Metadata", {}).get("sha256") != observed_sha:
        raise ValueError(f"descriptor SHA metadata mismatch: {key}")
    return json.loads(payload), {
        "key": key,
        "version_id": str(response["VersionId"]),
        "bytes": len(payload),
        "sha256": observed_sha,
        "etag": str(response["ETag"]).strip('"'),
    }


def head_artifact(
    client: Any,
    bucket: str,
    key: str,
    expected_bytes: int,
    expected_sha: str,
) -> dict[str, Any]:
    response = client.head_object(Bucket=bucket, Key=key)
    if int(response["ContentLength"]) != expected_bytes:
        raise ValueError(f"artifact byte count mismatch: {key}")
    if response.get("Metadata", {}).get("sha256") != expected_sha:
        raise ValueError(f"artifact SHA metadata mismatch: {key}")
    return {
        "key": key,
        "version_id": str(response["VersionId"]),
        "bytes": expected_bytes,
        "sha256": expected_sha,
        "etag": str(response["ETag"]).strip('"'),
    }


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.workers > 64:
        raise SystemExit("--workers must be in [1,64]")
    prefix = args.raw_prefix.rstrip("/") + "/"
    client = s3_client(args.profile, args.region)
    current = list_current_objects(client, args.bucket, prefix)
    if not current:
        raise SystemExit("Raw prefix is empty")
    current_by_key = {item["key"]: item for item in current}
    versions, delete_markers = list_versions(client, args.bucket, prefix)
    versions_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for version in versions:
        versions_by_key[version["key"]].append(version)
    noncurrent_versions = [item for item in versions if not item["is_latest"]]
    if delete_markers:
        raise SystemExit(f"Raw prefix has {len(delete_markers)} delete markers")
    if noncurrent_versions:
        raise SystemExit(
            f"Raw prefix has {len(noncurrent_versions)} non-current object versions"
        )
    if set(versions_by_key) != set(current_by_key):
        raise SystemExit("current-object and version key sets differ")
    if any(len(items) != 1 for items in versions_by_key.values()):
        raise SystemExit("Raw key has a version count other than one")
    for key, item in current_by_key.items():
        version = versions_by_key[key][0]
        if version["bytes"] != item["bytes"] or version["etag"] != item["etag"]:
            raise SystemExit(f"current/version identity mismatch: {key}")

    sequence_objects: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    upstream_objects: list[dict[str, Any]] = []
    unexpected_keys: list[str] = []
    for item in current:
        key = item["key"]
        if key.startswith(prefix + "UPSTREAM/"):
            upstream_objects.append(item)
            continue
        parts = sequence_key_parts(prefix, key)
        if parts is None:
            unexpected_keys.append(key)
            continue
        chunk, sequence_id, kind = parts
        if kind in sequence_objects[(chunk, sequence_id)]:
            raise SystemExit(f"duplicate Raw sequence artifact kind: {key}")
        sequence_objects[(chunk, sequence_id)][kind] = key
    if unexpected_keys:
        raise SystemExit(f"unexpected Raw keys: {unexpected_keys[:5]}")
    if len(sequence_objects) != EXPECTED_SEQUENCES:
        raise SystemExit(
            f"expected {EXPECTED_SEQUENCES} Raw sequences, observed {len(sequence_objects)}"
        )
    chunk_counts = Counter(chunk for chunk, _ in sequence_objects)
    if chunk_counts != Counter({chunk: EXPECTED_PER_CHUNK for chunk in CHUNKS}):
        raise SystemExit(f"unexpected per-chunk sequence counts: {dict(chunk_counts)}")
    expected_kinds = {"zips", "anno", "descriptor"}
    incomplete = [
        (identity, sorted(expected_kinds - set(objects)))
        for identity, objects in sequence_objects.items()
        if set(objects) != expected_kinds
    ]
    if incomplete:
        raise SystemExit(f"incomplete Raw sequence artifact sets: {incomplete[:5]}")

    descriptor_keys = [
        sequence_objects[identity]["descriptor"]
        for identity in sorted(sequence_objects)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        descriptor_results = list(
            executor.map(
                lambda key: get_descriptor(client, args.bucket, key), descriptor_keys
            )
        )
    descriptors: list[dict[str, Any]] = []
    descriptor_records: list[dict[str, Any]] = []
    artifact_requests: list[tuple[str, int, str]] = []
    raw_status_counts: Counter[str] = Counter()
    total_source_frames = 0
    total_box_count = 0
    for descriptor, descriptor_record in descriptor_results:
        identity = (str(descriptor["chunk"]), str(descriptor["sequence_id"]))
        if identity not in sequence_objects:
            raise SystemExit(f"descriptor identity is outside Raw layout: {identity}")
        if descriptor.get("schema_version") != "task194-trackingnet-raw-sequence/1":
            raise SystemExit(f"descriptor schema mismatch: {identity}")
        if descriptor.get("dataset") != "TrackingNet" or descriptor.get("split") != "train":
            raise SystemExit(f"descriptor source identity mismatch: {identity}")
        audit = descriptor["audit"]
        raw_status_counts[str(audit["status"])] += 1
        total_source_frames += int(audit["frame_count"])
        total_box_count += int(audit["box_count"])
        for descriptor_kind, layout_kind in (
            ("frames_zip", "zips"),
            ("annotation", "anno"),
        ):
            artifact = descriptor["artifacts"][descriptor_kind]
            artifact_bucket, artifact_key = parse_s3_uri(str(artifact["uri"]))
            if artifact_bucket != args.bucket:
                raise SystemExit(f"descriptor artifact bucket mismatch: {identity}")
            if artifact_key != sequence_objects[identity][layout_kind]:
                raise SystemExit(f"descriptor artifact URI mismatch: {identity}")
            artifact_requests.append(
                (artifact_key, int(artifact["bytes"]), str(artifact["sha256"]))
            )
        descriptors.append(descriptor)
        descriptor_records.append(descriptor_record)
    if raw_status_counts != Counter({"pass": EXPECTED_SEQUENCES}):
        raise SystemExit(f"Raw descriptor status counts are not all pass: {raw_status_counts}")
    if total_source_frames != total_box_count:
        raise SystemExit("complete Raw frame/box totals differ")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        artifact_records = list(
            executor.map(
                lambda request: head_artifact(
                    client, args.bucket, request[0], request[1], request[2]
                ),
                artifact_requests,
            )
        )
    payload_records = sorted(
        descriptor_records + artifact_records, key=lambda item: item["key"]
    )
    for record in payload_records:
        version = versions_by_key[record["key"]][0]
        if record["version_id"] != version["version_id"]:
            raise SystemExit(f"HEAD/GET VersionId differs from inventory: {record['key']}")
        if record["bytes"] != version["bytes"] or record["etag"] != version["etag"]:
            raise SystemExit(f"HEAD/GET identity differs from inventory: {record['key']}")

    upstream_records = [
        {
            **item,
            "version_id": versions_by_key[item["key"]][0]["version_id"],
        }
        for item in upstream_objects
    ]
    value = {
        "schema_version": "task194-raw-s3-audit/1",
        "status": "PASS",
        "bucket": args.bucket,
        "prefix": f"s3://{args.bucket}/{prefix}",
        "sequence_count": len(sequence_objects),
        "chunk_sequence_counts": dict(sorted(chunk_counts.items())),
        "sequence_artifact_object_count": len(payload_records),
        "sequence_artifact_bytes": sum(item["bytes"] for item in payload_records),
        "upstream_evidence_object_count": len(upstream_records),
        "upstream_evidence_bytes": sum(item["bytes"] for item in upstream_records),
        "total_current_object_count": len(current),
        "total_current_bytes": sum(item["bytes"] for item in current),
        "noncurrent_version_count": 0,
        "delete_marker_count": 0,
        "raw_status_counts": dict(sorted(raw_status_counts.items())),
        "total_source_frames": total_source_frames,
        "total_box_count": total_box_count,
        "checks": {
            "exact_chunk_counts": "PASS",
            "exact_three_object_sequence_sets": "PASS",
            "descriptor_full_readback_sha256": "PASS",
            "artifact_descriptor_size_sha256_binding": "PASS",
            "current_version_identity": "PASS",
            "no_noncurrent_versions": "PASS",
            "no_delete_markers": "PASS",
            "frame_box_total_agreement": "PASS",
        },
        "sequence_objects": payload_records,
        "upstream_evidence_objects": upstream_records,
    }
    value["inventory_digest"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json_bytes(value))
    print(
        json.dumps(
            {
                "status": "PASS",
                "sequence_count": value["sequence_count"],
                "sequence_artifact_object_count": value[
                    "sequence_artifact_object_count"
                ],
                "total_current_object_count": value["total_current_object_count"],
                "total_current_bytes": value["total_current_bytes"],
                "inventory_digest": value["inventory_digest"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
