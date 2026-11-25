#!/usr/bin/env python3
"""Independently audit every exact Task 341 Final object and sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from typing import Any
from urllib.parse import urlparse


TASK_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample_directory  # noqa: E402
from core.sample import verify_full_decode_and_pts  # noqa: E402
from src.pipeline import render  # noqa: E402


EXPECTED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "reference/01_synchronized_telemetry.mp4",
    "reference/02_annotation_style.mp4",
    "metadata.json",
)
SUMMARY_SCHEMA = "rv2v-task341-full-stream-summary/1"
AUDIT_SCHEMA = "rv2v-task341-full-audit/1"
SAMPLE_SCHEMA = "rv2v-task341-full-audit-sample/1"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("invalid S3 URI")
    return parsed.netloc, parsed.path.strip("/")


def write_json_create_only(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{get_ident()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream-summary", type=Path, required=True)
    parser.add_argument("--sample-audit-root", type=Path, required=True)
    parser.add_argument("--version-inventory", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--destination-uri", required=True)
    parser.add_argument("--registration-id", required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.audit_output.exists():
        audit = json.loads(args.audit_output.read_text(encoding="utf-8"))
        if audit.get("schema_version") != AUDIT_SCHEMA or audit.get("pass") is not True:
            raise ValueError("existing audit is not PASS")
        print(json.dumps(audit, sort_keys=True))
        return 0
    summary = json.loads(args.stream_summary.read_text(encoding="utf-8"))
    if (
        summary.get("schema_version") != SUMMARY_SCHEMA
        or summary.get("status") != "PASS"
        or summary.get("registration_id") != args.registration_id
        or summary.get("producing_commit") != args.producing_commit
        or summary.get("completed_sample_count") != args.expected_samples
        or summary.get("payload_object_count") != args.expected_samples * len(EXPECTED_FILES)
    ):
        raise ValueError("Full stream summary is incomplete or differs")

    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3", region_name=args.region,
        config=Config(max_pool_connections=max(32, args.workers * 2), retries={"max_attempts": 10}),
    )
    bucket, prefix = split_s3_uri(args.destination_uri)
    expected: dict[str, dict[str, Any]] = {}
    for sample in summary["samples"]:
        if tuple(value["relative"] for value in sample["objects"]) != EXPECTED_FILES:
            raise ValueError(f"sample object shape differs: {sample['sample_id']}")
        for item in sample["objects"]:
            if item["key"] in expected:
                raise ValueError(f"duplicate expected key: {item['key']}")
            expected[item["key"]] = item
    versions: dict[str, dict[str, Any]] = {}
    delete_markers = []
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for value in page.get("Versions", []):
            if value["Key"] in versions:
                raise ValueError(f"more than one S3 version: {value['Key']}")
            versions[value["Key"]] = value
        delete_markers.extend(page.get("DeleteMarkers", []))
    if set(versions) != set(expected) or delete_markers:
        raise ValueError("canonical Final key/version inventory differs")
    for key, value in versions.items():
        if value["VersionId"] != expected[key]["version_id"] or value.get("IsLatest") is not True:
            raise ValueError(f"canonical VersionId differs: {key}")

    version_lines = []
    for key in sorted(expected):
        item = expected[key]
        version_lines.append(json.dumps({
            "key": key, "version_id": item["version_id"], "bytes": item["bytes"],
            "sha256": item["sha256"], "etag": item["etag"], "sse": item["sse"],
        }, sort_keys=True, separators=(",", ":")))
    version_payload = "".join(line + "\n" for line in version_lines)
    args.version_inventory.parent.mkdir(parents=True, exist_ok=True)
    if args.version_inventory.exists():
        if args.version_inventory.read_text(encoding="utf-8") != version_payload:
            raise ValueError("existing version inventory differs")
    else:
        with args.version_inventory.open("x", encoding="utf-8") as handle:
            handle.write(version_payload)

    args.sample_audit_root.mkdir(parents=True, exist_ok=True)

    def audit_sample(sample: dict[str, Any]) -> dict[str, Any]:
        output = args.sample_audit_root / f"{sample['sample_id']}.json"
        if output.is_file():
            record = json.loads(output.read_text(encoding="utf-8"))
            if record.get("schema_version") != SAMPLE_SCHEMA or record.get("pass") is not True:
                raise ValueError(f"existing sample audit differs: {sample['sample_id']}")
            return record
        with tempfile.TemporaryDirectory(prefix="task341-audit-") as temporary:
            root = Path(temporary) / sample["sample_id"]
            root.mkdir()
            (root / "reference").mkdir()
            for item in sample["objects"]:
                response = client.get_object(
                    Bucket=bucket, Key=item["key"], VersionId=item["version_id"]
                )
                payload = response["Body"].read()
                if (
                    len(payload) != item["bytes"]
                    or sha256_bytes(payload) != item["sha256"]
                    or response.get("ServerSideEncryption") != "AES256"
                ):
                    raise ValueError(f"exact object readback differs: {item['key']}")
                destination = root / item["relative"]
                destination.write_bytes(payload)
            validate_sample_directory(root, expected_commit=args.producing_commit)
            metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
            for relative in EXPECTED_FILES:
                if relative.endswith(".mp4"):
                    verify_full_decode_and_pts(root / relative, render.FRAME_COUNT)
            if metadata["sample_id"] != sample["sample_id"]:
                raise ValueError("Metadata sample_id differs")
            optional = metadata["optional"]
            magnitude = optional["magnitude_color_audit"]
            ranges = magnitude["ranges"]
            if (
                magnitude.get("monotonic") is not True
                or magnitude.get("sign_ignored") is not True
                or ranges["SMALL"]["max"] > render.FIXED_SMALL_MAX
                or ranges["MEDIUM"]["min"] <= render.FIXED_SMALL_MAX
                or ranges["MEDIUM"]["max"] > render.FIXED_MEDIUM_MAX
                or ranges["LARGE"]["min"] <= render.FIXED_MEDIUM_MAX
            ):
                raise ValueError("absolute-error magnitude/color contract differs")
            assets = metadata["reference"]["assets"]
            if [value["path"] for value in assets] != list(EXPECTED_FILES[3:5]):
                raise ValueError("Reference inventory differs")
            record = {
                "schema_version": SAMPLE_SCHEMA,
                "sample_id": sample["sample_id"],
                "candidate_index": sample["candidate_index"],
                "source_id": sample["source_id"],
                "lab": sample["lab"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "payload_bytes": sample["payload_bytes"],
                "pass": True,
            }
        write_json_create_only(output, record)
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(audit_sample, summary["samples"]))
    records.sort(key=lambda value: value["candidate_index"])
    records_digest = hashlib.sha256(b"".join(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        for value in records
    )).hexdigest()
    audit = {
        "schema_version": AUDIT_SCHEMA,
        "pass": True,
        "registration_id": args.registration_id,
        "producing_commit": args.producing_commit,
        "candidate_count": summary["candidate_count"],
        "rejected_count": summary["rejected_count"],
        "rejected_reasons": summary["rejected_reasons"],
        "audited_sample_count": len(records),
        "audited_object_count": len(expected),
        "audited_bytes": sum(value["bytes"] for value in expected.values()),
        "version_inventory_file": args.version_inventory.name,
        "version_inventory_sha256": sha256_file(args.version_inventory),
        "sample_audit_records_sha256": records_digest,
        "checks": {
            "exact_version_set": "PASS",
            "exact_version_byte_readback": "PASS",
            "metadata_and_reference_identity": "PASS",
            "all_video_full_decode_and_pts": "PASS",
            "absolute_error_color_monotonicity": "PASS",
        },
    }
    write_json_create_only(args.audit_output, audit)
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
