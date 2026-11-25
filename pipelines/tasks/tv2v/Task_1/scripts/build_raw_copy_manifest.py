#!/usr/bin/env python3
"""Build a read-only, object-level S3 Raw copy manifest.

This script never calls an S3 write API. It lists each selected source prefix, maps native
relative keys into the Task_1 canonical Raw prefix, and reports destination collisions.
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Iterator
from urllib.parse import urlparse

import boto3


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    prefix = parsed.path.strip("/")
    return parsed.netloc, f"{prefix}/" if prefix else ""


def list_objects(client, bucket: str, prefix: str) -> Iterator[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        yield from page.get("Contents", [])


def is_excluded(relative_key: str, patterns: list[str]) -> bool:
    path = PurePosixPath(relative_key)
    return any(path.match(pattern) or fnmatch.fnmatch(relative_key, pattern) for pattern in patterns)


def canonical_json_line(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def build_manifest(
    registry: dict[str, Any],
    manifest_output: Path,
    summary_output: Path,
    selected_source_ids: set[str],
) -> dict[str, Any]:
    client = boto3.client("s3")
    destination_bucket, destination_root = parse_s3_uri(registry["task"]["raw_prefix"])

    existing_destination = {
        item["Key"]: {
            "size": int(item["Size"]),
            "etag": item.get("ETag", "").strip('"'),
        }
        for item in list_objects(client, destination_bucket, destination_root)
    }

    families = registry["source_families"]
    if selected_source_ids:
        known = {family["source_id"] for family in families}
        unknown = selected_source_ids - known
        if unknown:
            raise ValueError(f"Unknown source_id values: {sorted(unknown)}")
        families = [family for family in families if family["source_id"] in selected_source_ids]

    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    family_summaries: list[dict[str, Any]] = []
    totals = {
        "listed_objects": 0,
        "listed_bytes": 0,
        "selected_objects": 0,
        "selected_bytes": 0,
        "excluded_objects": 0,
        "excluded_bytes": 0,
        "copy_objects": 0,
        "copy_bytes": 0,
        "skip_existing_identical_objects": 0,
        "skip_existing_identical_bytes": 0,
        "reference_only_objects": 0,
        "reference_only_bytes": 0,
        "blocked_collision_objects": 0,
        "blocked_collision_bytes": 0,
    }

    with manifest_output.open("wb") as raw_stream:
        with gzip.GzipFile(fileobj=raw_stream, mode="wb", mtime=0) as compressed:
            for family in families:
                source_id = family["source_id"]
                source_bucket, source_prefix = parse_s3_uri(family["selected_source_uri"])
                destination_prefix = (
                    destination_root + family["destination_prefix"].strip("/") + "/"
                )
                copy_policy = family.get("copy_policy", "copy")
                if copy_policy not in {"copy", "reference_only"}:
                    raise ValueError(f"{source_id}: unsupported copy_policy {copy_policy!r}")
                pointer_key = family.get("canonical_pointer_key")
                if copy_policy == "reference_only" and not pointer_key:
                    raise ValueError(f"{source_id}: reference_only requires canonical_pointer_key")
                exclude_globs = list(family.get("exclude_globs", []))
                observed_objects = 0
                observed_bytes = 0
                selected_objects = 0
                selected_bytes = 0
                excluded_objects = 0
                excluded_bytes = 0
                action_counts: dict[str, int] = {}
                action_bytes: dict[str, int] = {}

                for item in list_objects(client, source_bucket, source_prefix):
                    source_key = item["Key"]
                    relative_key = source_key.removeprefix(source_prefix)
                    if not relative_key:
                        continue
                    size = int(item["Size"])
                    etag = item.get("ETag", "").strip('"')
                    observed_objects += 1
                    observed_bytes += size

                    if is_excluded(relative_key, exclude_globs):
                        excluded_objects += 1
                        excluded_bytes += size
                        continue

                    selected_objects += 1
                    selected_bytes += size
                    destination_key = destination_prefix + relative_key
                    if copy_policy == "reference_only":
                        action = "reference_only"
                        destination = {
                            "pointer_uri": (
                                f"s3://{destination_bucket}/"
                                f"{destination_root}{pointer_key}"
                            )
                        }
                    else:
                        existing = existing_destination.get(destination_key)
                        if existing is None:
                            action = "copy"
                        elif existing["size"] == size and existing["etag"] == etag:
                            action = "skip_existing_identical"
                        else:
                            action = "block_collision"
                        destination = {
                            "bucket": destination_bucket,
                            "key": destination_key,
                            "uri": f"s3://{destination_bucket}/{destination_key}",
                        }
                    action_counts[action] = action_counts.get(action, 0) + 1
                    action_bytes[action] = action_bytes.get(action, 0) + size

                    record = {
                        "action": action,
                        "destination": destination,
                        "etag": etag,
                        "relative_key": relative_key,
                        "size": size,
                        "source": {
                            "bucket": source_bucket,
                            "key": source_key,
                            "uri": f"s3://{source_bucket}/{source_key}",
                        },
                        "source_id": source_id,
                        "copy_policy": copy_policy,
                    }
                    line = canonical_json_line(record)
                    compressed.write(line)
                    digest.update(line)

                registry_objects = int(family["objects"])
                registry_bytes = int(family["bytes"])
                registry_match = (
                    observed_objects == registry_objects and observed_bytes == registry_bytes
                )
                family_summaries.append(
                    {
                        "source_id": source_id,
                        "source_uri": family["selected_source_uri"],
                        "copy_policy": copy_policy,
                        "destination_prefix": (
                            f"s3://{destination_bucket}/{destination_prefix}"
                        ),
                        "registry_objects": registry_objects,
                        "registry_bytes": registry_bytes,
                        "listed_objects": observed_objects,
                        "listed_bytes": observed_bytes,
                        "registry_match": registry_match,
                        "selected_objects": selected_objects,
                        "selected_bytes": selected_bytes,
                        "excluded_objects": excluded_objects,
                        "excluded_bytes": excluded_bytes,
                        "actions": action_counts,
                        "action_bytes": action_bytes,
                    }
                )
                totals["listed_objects"] += observed_objects
                totals["listed_bytes"] += observed_bytes
                totals["selected_objects"] += selected_objects
                totals["selected_bytes"] += selected_bytes
                totals["excluded_objects"] += excluded_objects
                totals["excluded_bytes"] += excluded_bytes
                totals["copy_objects"] += action_counts.get("copy", 0)
                totals["copy_bytes"] += action_bytes.get("copy", 0)
                totals["skip_existing_identical_objects"] += action_counts.get(
                    "skip_existing_identical", 0
                )
                totals["skip_existing_identical_bytes"] += action_bytes.get(
                    "skip_existing_identical", 0
                )
                totals["reference_only_objects"] += action_counts.get("reference_only", 0)
                totals["reference_only_bytes"] += action_bytes.get("reference_only", 0)
                totals["blocked_collision_objects"] += action_counts.get(
                    "block_collision", 0
                )
                totals["blocked_collision_bytes"] += action_bytes.get(
                    "block_collision", 0
                )

    registry_mismatches = [
        item["source_id"] for item in family_summaries if not item["registry_match"]
    ]
    summary = {
        "schema_version": "tv2v-raw-copy-manifest/0.1-draft",
        "mode": "read-only-dry-run",
        "task_id": registry["task"]["task_id"],
        "registry_status": registry["status"],
        "destination_root": registry["task"]["raw_prefix"],
        "source_ids": [item["source_id"] for item in family_summaries],
        "manifest_file": manifest_output.name,
        "manifest_uncompressed_sha256": digest.hexdigest(),
        "destination_existing_objects": len(existing_destination),
        "families": family_summaries,
        "totals": totals,
        "blockers": {
            "registry_mismatches": registry_mismatches,
            "destination_collisions": totals["blocked_collision_objects"],
        },
        "status": (
            "PASS"
            if not registry_mismatches and totals["blocked_collision_objects"] == 0
            else "BLOCKED"
        ),
    }
    summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a read-only object-level S3 Raw copy manifest"
    )
    task_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--registry",
        type=Path,
        default=task_root / "source_registry.draft.json",
    )
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument(
        "--source-id",
        action="append",
        default=[],
        help="Limit the dry run to one source_id; repeat for multiple sources",
    )
    args = parser.parse_args()

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    summary = build_manifest(
        registry,
        args.manifest_output,
        args.summary_output,
        set(args.source_id),
    )
    print(json.dumps(summary["totals"], sort_keys=True))
    print(f"status={summary['status']}")
    print(f"summary={args.summary_output}")
    print(f"manifest={args.manifest_output}")
    if summary["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
