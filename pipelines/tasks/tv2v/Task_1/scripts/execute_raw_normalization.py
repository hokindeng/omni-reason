#!/usr/bin/env python3
"""Execute an exact, resumable Task_1 Raw normalization manifest."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def load_manifest(path: Path) -> tuple[list[dict[str, Any]], str]:
    records = []
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for raw_line in stream:
            digest.update(raw_line)
            records.append(json.loads(raw_line))
    return records, digest.hexdigest()


def selected_family_stats(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for record in records:
        source_id = record["source_id"]
        item = stats.setdefault(
            source_id,
            {
                "objects": 0,
                "bytes": 0,
                "action": record["action"],
                "inventory_digest": hashlib.sha256(),
            },
        )
        if item["action"] != record["action"]:
            raise ValueError(f"{source_id}: mixed manifest actions")
        item["objects"] += 1
        item["bytes"] += int(record["size"])
        item["inventory_digest"].update(canonical_json(record))
    for item in stats.values():
        item["inventory_sha256"] = item.pop("inventory_digest").hexdigest()
    return stats


def destination_for(
    record: dict[str, Any],
    canonical_root: str,
    alternate_root: str | None = None,
) -> tuple[str, str]:
    canonical_bucket, canonical_prefix = parse_s3_uri(canonical_root)
    destination = record["destination"]
    if record["action"] != "copy":
        raise ValueError("destination_for accepts copy records only")
    if destination["bucket"] != canonical_bucket:
        raise ValueError("manifest destination bucket does not match registry")
    expected_prefix = canonical_prefix.rstrip("/") + "/"
    key = destination["key"]
    if not key.startswith(expected_prefix):
        raise ValueError(f"manifest destination escapes canonical root: {key}")
    relative_key = key.removeprefix(expected_prefix)
    if alternate_root is None:
        return canonical_bucket, key
    alternate_bucket, alternate_prefix = parse_s3_uri(alternate_root)
    return alternate_bucket, alternate_prefix.rstrip("/") + "/" + relative_key


def expected_metadata(record: dict[str, Any], manifest_sha: str) -> dict[str, str]:
    return {
        "tv2v-source-etag": record["etag"],
        "tv2v-source-size": str(record["size"]),
        "tv2v-manifest-sha256": manifest_sha,
        "tv2v-source-id": record["source_id"],
    }


def verify_existing(
    client,
    bucket: str,
    key: str,
    record: dict[str, Any],
    manifest_sha: str,
) -> str:
    try:
        head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return "missing"
        raise
    metadata = head.get("Metadata", {})
    expected = expected_metadata(record, manifest_sha)
    if int(head["ContentLength"]) == int(record["size"]) and all(
        metadata.get(key_name) == value for key_name, value in expected.items()
    ):
        return "identical"
    raise RuntimeError(f"destination collision: s3://{bucket}/{key}")


def copy_and_verify(
    client,
    record: dict[str, Any],
    destination: tuple[str, str],
    manifest_sha: str,
) -> dict[str, Any]:
    bucket, key = destination
    existing = verify_existing(client, bucket, key, record, manifest_sha)
    if existing == "identical":
        return {"status": "skip_existing_identical", "bytes": int(record["size"])}

    source = record["source"]
    response = client.copy_object(
        Bucket=bucket,
        Key=key,
        CopySource={"Bucket": source["bucket"], "Key": source["key"]},
        MetadataDirective="REPLACE",
        Metadata=expected_metadata(record, manifest_sha),
        ChecksumAlgorithm="SHA256",
    )
    verified = verify_existing(client, bucket, key, record, manifest_sha)
    if verified != "identical":
        raise RuntimeError(f"post-copy verification failed: s3://{bucket}/{key}")
    return {
        "status": "copied",
        "bytes": int(record["size"]),
        "checksum_sha256": response.get("CopyObjectResult", {}).get("ChecksumSHA256"),
    }


def put_exact_json(client, uri: str, value: dict[str, Any], manifest_sha: str) -> str:
    bucket, key = parse_s3_uri(uri)
    body = canonical_json(value)
    body_sha = hashlib.sha256(body).hexdigest()
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        if (
            int(head["ContentLength"]) == len(body)
            and head.get("Metadata", {}).get("tv2v-body-sha256") == body_sha
            and head.get("Metadata", {}).get("tv2v-manifest-sha256") == manifest_sha
        ):
            return "skip_existing_identical"
        raise RuntimeError(f"destination collision: {uri}")

    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=body,
        ContentType="application/json",
        ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode("ascii"),
        Metadata={
            "tv2v-body-sha256": body_sha,
            "tv2v-manifest-sha256": manifest_sha,
        },
    )
    return "written"


def put_exact_file(
    client,
    uri: str,
    path: Path,
    content_type: str,
    manifest_sha: str,
) -> str:
    bucket, key = parse_s3_uri(uri)
    body_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        if (
            int(head["ContentLength"]) == size
            and head.get("Metadata", {}).get("tv2v-body-sha256") == body_sha
            and head.get("Metadata", {}).get("tv2v-manifest-sha256") == manifest_sha
        ):
            return "skip_existing_identical"
        raise RuntimeError(f"destination collision: {uri}")

    with path.open("rb") as stream:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=stream,
            ContentType=content_type,
            ChecksumSHA256=base64.b64encode(bytes.fromhex(body_sha)).decode("ascii"),
            Metadata={
                "tv2v-body-sha256": body_sha,
                "tv2v-manifest-sha256": manifest_sha,
            },
        )
    return "written"


def pointer_record(
    registry: dict[str, Any],
    family: dict[str, Any],
    stats: dict[str, Any],
    manifest_sha: str,
    canonical_pointer_uri: str,
    backup_pointer_uri: str,
) -> dict[str, Any]:
    return {
        "schema_version": "tv2v-raw-source-pointer/0.1",
        "task_id": registry["task"]["task_id"],
        "source_id": family["source_id"],
        "dataset_name": family["dataset_name"],
        "copy_policy": "reference_only",
        "copy_policy_reason": family["copy_policy_reason"],
        "selected_source_uri": family["selected_source_uri"],
        "selected_objects": stats["objects"],
        "selected_bytes": stats["bytes"],
        "source_inventory_sha256": stats["inventory_sha256"],
        "raw_manifest_uncompressed_sha256": manifest_sha,
        "canonical_pointer_uri": canonical_pointer_uri,
        "backup_pointer_uri": backup_pointer_uri,
        "terms_record": "2026-07-26_source-terms-audit.md",
        "medical_objects_duplicated": False,
        "traceability_rule": (
            "Task_1 sample metadata records this pointer URI plus the exact upstream source "
            "object URI and relative key."
        ),
    }


def prefixed_uri(root: str, relative_key: str) -> str:
    return root.rstrip("/") + "/" + relative_key.lstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--backup-prefix")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    records, manifest_sha = load_manifest(args.manifest)
    if manifest_sha != args.expected_manifest_sha256:
        raise ValueError(
            f"manifest SHA mismatch: expected {args.expected_manifest_sha256}, got {manifest_sha}"
        )
    if registry["raw_copy_dry_run"]["manifest_uncompressed_sha256"] != manifest_sha:
        raise ValueError("registry is not bound to this manifest")
    if args.execute and not args.backup_prefix:
        raise ValueError("--execute requires --backup-prefix for same-day retained-data backup")

    canonical_root = registry["task"]["raw_prefix"]
    copy_records = [record for record in records if record["action"] == "copy"]
    reference_records = [record for record in records if record["action"] == "reference_only"]
    stats = selected_family_stats(records)
    family_by_id = {
        family["source_id"]: family for family in registry["source_families"]
    }
    reference_ids = sorted(
        source_id for source_id, item in stats.items() if item["action"] == "reference_only"
    )
    plan = {
        "schema_version": "tv2v-raw-normalization-execution/0.1",
        "mode": "execute" if args.execute else "dry-run",
        "task_id": registry["task"]["task_id"],
        "manifest_uncompressed_sha256": manifest_sha,
        "canonical_raw_prefix": canonical_root,
        "backup_prefix": args.backup_prefix,
        "copy_objects_per_destination": len(copy_records),
        "copy_bytes_per_destination": sum(int(record["size"]) for record in copy_records),
        "reference_only_objects": len(reference_records),
        "reference_only_source_ids": reference_ids,
        "pointer_objects_per_destination": len(reference_ids),
        "artifact_objects_per_destination": 3,
        "destinations": 2 if args.backup_prefix else 1,
        "status": "DRY_RUN_PASS" if not args.execute else "RUNNING",
    }

    if not args.execute:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
        return

    client = boto3.client("s3")
    result_counts: dict[str, int] = defaultdict_int()
    result_bytes: dict[str, int] = defaultdict_int()
    destinations = [("canonical", canonical_root), ("backup", args.backup_prefix)]
    futures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for destination_name, destination_root in destinations:
            for record in copy_records:
                destination = destination_for(
                    record,
                    canonical_root,
                    None if destination_name == "canonical" else destination_root,
                )
                future = executor.submit(
                    copy_and_verify,
                    client,
                    record,
                    destination,
                    manifest_sha,
                )
                futures[future] = destination_name
        for future in as_completed(futures):
            destination_name = futures[future]
            result = future.result()
            key = f"{destination_name}:{result['status']}"
            result_counts[key] += 1
            result_bytes[key] += int(result["bytes"])

    pointer_results: dict[str, str] = {}
    for source_id in reference_ids:
        family = family_by_id[source_id]
        pointer_key = family["canonical_pointer_key"]
        canonical_pointer_uri = prefixed_uri(canonical_root, pointer_key)
        backup_pointer_uri = prefixed_uri(args.backup_prefix, pointer_key)
        pointer = pointer_record(
            registry,
            family,
            stats[source_id],
            manifest_sha,
            canonical_pointer_uri,
            backup_pointer_uri,
        )
        pointer_results[f"canonical:{source_id}"] = put_exact_json(
            client, canonical_pointer_uri, pointer, manifest_sha
        )
        pointer_results[f"backup:{source_id}"] = put_exact_json(
            client, backup_pointer_uri, pointer, manifest_sha
        )

    artifact_results: dict[str, str] = {}
    for destination_name, destination_root in destinations:
        artifact_results[f"{destination_name}:registry"] = put_exact_file(
            client,
            prefixed_uri(destination_root, "_SOURCE_REGISTRY.json"),
            args.registry,
            "application/json",
            manifest_sha,
        )
        artifact_results[f"{destination_name}:manifest"] = put_exact_file(
            client,
            prefixed_uri(destination_root, "_RAW_COPY_MANIFEST.jsonl.gz"),
            args.manifest,
            "application/gzip",
            manifest_sha,
        )

    plan.update(
        {
            "status": "PASS",
            "copy_results": dict(sorted(result_counts.items())),
            "copy_result_bytes": dict(sorted(result_bytes.items())),
            "pointer_results": pointer_results,
            "artifact_results": artifact_results,
        }
    )
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for _, destination_root in destinations:
        put_exact_json(
            client,
            prefixed_uri(destination_root, "_RAW_NORMALIZATION_SUMMARY.json"),
            plan,
            manifest_sha,
        )
    print(json.dumps({"status": "PASS", "copy_results": plan["copy_results"]}))


def defaultdict_int() -> dict[str, int]:
    return defaultdict(int)


if __name__ == "__main__":
    main()
