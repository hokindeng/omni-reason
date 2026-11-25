#!/usr/bin/env python3
"""Completely read back and audit one formal Task 256 RV2V Validation run."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import validate_sample_directory  # noqa: E402
from src.pipeline.catalog import load_inventory  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG, REFERENCE_PATHS  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    CORE_FILES,
    probe_video,
    sha256_file,
    validate_reference_relationship,
)


def split_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("expected S3 URI")
    bucket, separator, prefix = uri[5:].partition("/")
    if not separator or not prefix:
        raise ValueError("incomplete S3 URI")
    return bucket, prefix.rstrip("/")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def list_objects(client: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    rows: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        rows.extend(page.get("Contents", []))
    return sorted(rows, key=lambda row: row["Key"])


def version_audit(client: Any, bucket: str, prefix: str) -> dict[str, int]:
    versions = latest = deletion_markers = 0
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        rows = page.get("Versions", [])
        versions += len(rows)
        latest += sum(bool(row["IsLatest"]) for row in rows)
        deletion_markers += len(page.get("DeleteMarkers", []))
    return {
        "version_count": versions,
        "latest_version_count": latest,
        "deletion_marker_count": deletion_markers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--generation-audit", type=Path, required=True)
    parser.add_argument("--resume-audit", type=Path, required=True)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--task-tree-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-uri", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--externally-verified-version-count", type=int)
    parser.add_argument("--externally-verified-latest-version-count", type=int)
    parser.add_argument("--externally-verified-deletion-marker-count", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.download_root.exists():
        raise FileExistsError("audit output and download root must both be new")
    if len(args.producing_commit) != 40 or len(args.run_id) != 64:
        raise ValueError("invalid producing commit or run ID")
    inventory = load_inventory(args.inventory, require_complete=True)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    sample_rows = selection["samples"]
    sample_ids = [str(row["sample_id"]) for row in sample_rows]
    if len(sample_ids) != 8 or len(set(sample_ids)) != 8:
        raise ValueError("formal Task 256 Validation must contain eight unique samples")
    indices = [int(row["candidate_index"]) for row in sample_rows]
    expected_names = set(CORE_FILES) | set(REFERENCE_PATHS)

    generation = json.loads(args.generation_audit.read_text(encoding="utf-8"))
    resume = json.loads(args.resume_audit.read_text(encoding="utf-8"))
    common = {
        "mode": "validation",
        "run_id": args.run_id,
        "generation_commit": args.producing_commit,
        "inventory_digest": inventory["inventory_digest"],
        "output_prefix": args.prefix.rstrip("/") + "/",
        "sample_count": 8,
        "core_object_count": 32,
        "reference_object_count": 24,
        "payload_object_count": 56,
        "candidate_indices": indices,
        "all_valid": True,
    }
    for name, report, created, resumed in (
        ("generation", generation, 8, 0),
        ("resume", resume, 0, 8),
    ):
        for key, value in common.items():
            if report.get(key) != value:
                raise ValueError(f"{name} audit field drift: {key}")
        if (
            report.get("created_sample_count") != created
            or report.get("resumed_sample_count") != resumed
        ):
            raise ValueError(f"{name} audit resume counters drift")
        if any(
            not row["local"]["raw_relationship_verified"]
            or not row["local"]["reference_relationship_verified"]
            or not row["readback"]["raw_relationship_verified"]
            or not row["readback"]["reference_relationship_verified"]
            or row["readback"]["payload_object_count"] != 7
            for row in report["samples"]
        ):
            raise ValueError(f"{name} audit contains an invalid sample relationship")
    generation_identities = {
        f"{row['local']['sample_id']}/{path}": identity
        for row in generation["samples"]
        for path, identity in row["uploaded"].items()
    }
    resume_identities = {
        f"{row['local']['sample_id']}/{path}": identity
        for row in resume["samples"]
        for path, identity in row["uploaded"].items()
    }
    if generation_identities != resume_identities or len(generation_identities) != 56:
        raise ValueError("generation/resume S3 VersionId inventory differs")

    client = boto3.client("s3", region_name="us-east-2")
    bucket, prefix = split_s3_uri(args.prefix)
    objects = list_objects(client, bucket, prefix)
    if len(objects) != 56:
        raise ValueError(f"expected 56 canonical payload objects, found {len(objects)}")
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    name_counts: Counter[str] = Counter()
    for row in objects:
        relative = row["Key"][len(prefix) + 1 :]
        sample_id, separator, name = relative.partition("/")
        if not separator or name not in expected_names:
            raise ValueError(f"unexpected Validation object: {relative}")
        if name in grouped.setdefault(sample_id, {}):
            raise ValueError(f"duplicate Validation object: {relative}")
        grouped[sample_id][name] = row
        name_counts[name] += 1
    if sorted(grouped) != sample_ids or any(
        set(rows) != expected_names for rows in grouped.values()
    ):
        raise ValueError("Validation sample inventory differs from sealed selection")

    args.download_root.mkdir(parents=True)

    def download(item: dict[str, Any]) -> dict[str, Any]:
        relative = item["Key"][len(prefix) + 1 :]
        destination = args.download_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        head = client.head_object(
            Bucket=bucket, Key=item["Key"], ChecksumMode="ENABLED"
        )
        version_id = str(head.get("VersionId") or "")
        digest = str(head.get("Metadata", {}).get("sha256") or "")
        if not version_id or len(digest) != 64 or head.get("ServerSideEncryption") != "AES256":
            raise ValueError(f"incomplete version/checksum/SSE identity: {relative}")
        response = client.get_object(
            Bucket=bucket,
            Key=item["Key"],
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        with destination.open("wb") as handle:
            while chunk := response["Body"].read(1024 * 1024):
                handle.write(chunk)
        response["Body"].close()
        if destination.stat().st_size != head["ContentLength"] or file_sha256(destination) != digest:
            raise ValueError(f"versioned readback differs: {relative}")
        return {
            "relative": relative,
            "bytes": head["ContentLength"],
            "sha256": digest,
            "version_id": version_id,
            "etag": str(head["ETag"]).strip('"'),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        downloaded = list(pool.map(download, objects))

    scene_rows = {
        (str(row["split"]), str(row["segment_id"])): row
        for row in inventory["scenes"]
    }
    sample_audits = []
    for selected in sample_rows:
        sample_id = selected["sample_id"]
        sample_root = args.download_root / sample_id
        contract = validate_sample_directory(
            sample_root, expected_commit=args.producing_commit
        )
        metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
        if (sample_root / "prompt.txt").read_bytes() != DEFAULT_CONFIG.prompt.encode("utf-8"):
            raise ValueError(f"Prompt drift: {sample_id}")
        source_window = metadata["optional"]["source_window"]
        key = (str(selected["split"]), str(selected["segment_id"]))
        if (
            source_window["candidate_index"] != selected["candidate_index"]
            or metadata["optional"]["source_identity"]
            != scene_rows[key]["raw_identity"]
        ):
            raise ValueError(f"source/Raw identity drift: {sample_id}")
        input_probe = probe_video(sample_root / "input_video.mp4")
        target_probe = probe_video(sample_root / "target_video.mp4")
        if input_probe != target_probe:
            raise ValueError(f"Input/Target media geometry drift: {sample_id}")
        reference = validate_reference_relationship(
            sample_root, target_probe=target_probe
        )
        sample_audits.append(
            {
                "sample_id": sample_id,
                "candidate_index": selected["candidate_index"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "payload_object_count": contract["payload_object_count"],
                "reference_object_count": reference["reference_object_count"],
                "media": input_probe.metadata_dict("input_video.mp4"),
                "reference_relationship_verified": True,
            }
        )

    external_versions = (
        args.externally_verified_version_count,
        args.externally_verified_latest_version_count,
        args.externally_verified_deletion_marker_count,
    )
    if any(value is not None for value in external_versions):
        if any(value is None for value in external_versions):
            raise ValueError("all three independent version counts are required")
        versions = {
            "version_count": args.externally_verified_version_count,
            "latest_version_count": args.externally_verified_latest_version_count,
            "deletion_marker_count": args.externally_verified_deletion_marker_count,
            "verified_by": "independent-read-only-list-object-versions",
        }
    else:
        versions = {
            **version_audit(client, bucket, prefix),
            "verified_by": "audit-principal-list-object-versions",
        }
    if versions != {
        "version_count": 56,
        "latest_version_count": 56,
        "deletion_marker_count": 0,
        "verified_by": versions["verified_by"],
    }:
        raise ValueError(f"Validation version history drift: {versions}")
    payload_bytes = sum(int(row["bytes"]) for row in downloaded)
    if payload_bytes != generation["payload_bytes"] or payload_bytes != resume["payload_bytes"]:
        raise ValueError("Validation payload byte count differs from generation reports")

    report = {
        "schema_version": "rv2v-task256-s3-readback/1",
        "recorded_at_utc": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "task": "Task_256_lane_topology_annotation",
        "stage": "gate-b-validation",
        "run_id": args.run_id,
        "producing_commit": args.producing_commit,
        "relevant_task_tree_sha256": args.task_tree_sha256,
        "s3_prefix": args.prefix.rstrip("/") + "/",
        "report_uri": args.report_uri,
        "source_inventory_sha256": sha256_file(args.inventory),
        "source_inventory_digest": inventory["inventory_digest"],
        "selection_manifest_sha256": sha256_file(args.selection),
        "selected_sample_ids": sample_ids,
        "selected_candidate_indices": indices,
        "sample_count": 8,
        "core_object_count": 32,
        "reference_object_count": 24,
        "payload_object_count": 56,
        "payload_bytes": payload_bytes,
        "object_name_counts": dict(sorted(name_counts.items())),
        "version_inventory": versions,
        "generation_audit_sha256": sha256_file(args.generation_audit),
        "resume_audit_sha256": sha256_file(args.resume_audit),
        "all_metadata_1_0_valid": True,
        "all_reference_relationships_valid": True,
        "all_source_raw_identities_valid": True,
        "resume_without_new_versions_verified": True,
        "samples": sample_audits,
        "objects": sorted(downloaded, key=lambda row: row["relative"]),
        "verification": "complete-versioned-s3-readback",
        "human_attestation": "pending"
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "sha256": file_sha256(args.output)}))


if __name__ == "__main__":
    main()
