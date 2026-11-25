#!/usr/bin/env python3
"""Generate byte-preserving Task 7 Validation or Full samples."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import mimetypes
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import build_sample_metadata, sha256_file  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.config import (  # noqa: E402
    FULL_MANIFEST_SCHEMA,
    FULL_GENERATION_RECEIPT_SCHEMA,
    FINAL_URI_ROOT,
    GENERATION_RECEIPT_SCHEMA,
    REFERENCE_PATH,
    SELECTION_SCHEMA,
    SOURCE_INVENTORY_SHA256,
    TASK_ID,
    TASK_NAME,
    VALIDATION_URI_ROOT,
)
from src.manifest import load_generation_manifest  # noqa: E402
from src.source import extract_from_local, extract_from_s3, parse_s3_uri  # noqa: E402


OUTPUT_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    REFERENCE_PATH,
    "metadata.json",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _stream_sha256(body: Any) -> str:
    value = hashlib.sha256()
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        value.update(chunk)
    return value.hexdigest()


def _not_found(error: Exception) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") in {
        "404", "NoSuchKey", "NotFound"
    }


def _head_if_exists(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except Exception as error:
        if _not_found(error):
            return None
        raise


def _local_object_records(sample_root: Path) -> list[dict[str, Any]]:
    return [
        {
            "relative": f"{sample_root.name}/{relative}",
            "bytes": (sample_root / relative).stat().st_size,
            "sha256": sha256_file(sample_root / relative),
            "etag": None,
            "checksum_sha256": None,
            "version_id": None,
        }
        for relative in OUTPUT_FILES
    ]


def install_local_sample(sample_root: Path, output_root: Path, commit: str) -> dict[str, Any]:
    destination = output_root / sample_root.name
    if destination.exists():
        if not destination.is_dir() or {p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()} != set(OUTPUT_FILES):
            raise FileExistsError(f"partial local sample cannot resume: {destination}")
        validate_sample_directory(destination, expected_commit=commit)
        for relative in OUTPUT_FILES:
            if sha256_file(destination / relative) != sha256_file(sample_root / relative):
                raise RuntimeError(f"existing local sample differs: {relative}")
        return {"resumed": True, "objects": _local_object_records(destination)}
    shutil.copytree(sample_root, destination)
    return {"resumed": False, "objects": _local_object_records(destination)}


def validate_destination_prefix(value: str, schema: str = SELECTION_SCHEMA) -> None:
    if schema == FULL_MANIFEST_SCHEMA:
        if value.rstrip("/") + "/" != FINAL_URI_ROOT:
            raise ValueError("Full destination must be the canonical Task 7 Final root")
        bucket, key = parse_s3_uri(value)
        if bucket != "__OMNI_RV2V_BUCKET__" or key.rstrip("/") + "/" != FINAL_URI_ROOT.split("/", 3)[3]:
            raise ValueError("Full destination must be the canonical Task 7 Final root")
        return
    if schema != SELECTION_SCHEMA or not value.startswith(VALIDATION_URI_ROOT):
        raise ValueError("destination must be under the canonical Task 7 Validation root")
    bucket, key = parse_s3_uri(value)
    parts = key.split("/")
    if (
        bucket != "__OMNI_RV2V_BUCKET__"
        or len(parts) != 5
        or parts[-1] != "gate-b"
        or len(parts[-2]) != 64
        or any(character not in "0123456789abcdef" for character in parts[-2])
    ):
        raise ValueError("destination must be a content-addressed Task 7 Gate B run prefix")


def _verify_s3_object(
    client: Any, *, bucket: str, key: str, path: Path, head: dict[str, Any]
) -> dict[str, Any]:
    digest = sha256_file(path)
    if (
        int(head["ContentLength"]) != path.stat().st_size
        or head.get("Metadata", {}).get("sha256") != digest
        or not head.get("VersionId")
        or not head.get("ChecksumSHA256")
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise RuntimeError(f"destination object identity differs: {key}")
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=head["VersionId"], ChecksumMode="ENABLED"
    )
    if (
        response.get("VersionId") != head["VersionId"]
        or response.get("ChecksumSHA256") != head["ChecksumSHA256"]
        or _stream_sha256(response["Body"]) != digest
    ):
        raise RuntimeError(f"destination object readback differs: {key}")
    tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(
            Bucket=bucket, Key=key, VersionId=head["VersionId"]
        ).get("TagSet", [])
    }
    if tags.get("Owner") != "task-owner" or tags.get("Task") != TASK_ID:
        raise RuntimeError(f"destination object ownership tags differ: {key}")
    return {
        "bytes": path.stat().st_size,
        "sha256": digest,
        "etag": head["ETag"],
        "checksum_sha256": head["ChecksumSHA256"],
        "version_id": head["VersionId"],
    }


def publish_s3_sample(
    client: Any,
    sample_root: Path,
    destination_prefix: str,
    *,
    allow_partial_resume: bool = False,
) -> dict[str, Any]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    inventory = {
        relative: head
        for relative in OUTPUT_FILES
        if (head := _head_if_exists(client, bucket, f"{prefix}/{sample_root.name}/{relative}"))
    }
    if inventory and set(inventory) != set(OUTPUT_FILES) and not allow_partial_resume:
        raise FileExistsError("partial S3 sample cannot resume; abandon this run prefix")
    for relative, head in inventory.items():
        _verify_s3_object(
            client,
            bucket=bucket,
            key=f"{prefix}/{sample_root.name}/{relative}",
            path=sample_root / relative,
            head=head,
        )
    records = []
    resumed = bool(inventory)
    if set(inventory) != set(OUTPUT_FILES):
        for relative in (item for item in OUTPUT_FILES if item not in inventory):
            path = sample_root / relative
            digest = sha256_file(path)
            content_type = mimetypes.guess_type(relative)[0] or "application/octet-stream"
            if relative == "metadata.json":
                content_type = "application/json"
            elif relative == "prompt.txt":
                content_type = "text/plain; charset=utf-8"
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=f"{prefix}/{sample_root.name}/{relative}",
                    Body=body,
                    ContentType=content_type,
                    Metadata={"sha256": digest},
                    ChecksumAlgorithm="SHA256",
                    ServerSideEncryption="AES256",
                    Tagging=urlencode({"Owner": "task-owner", "Task": TASK_ID}),
                    IfNoneMatch="*",
                )
        inventory = {
            relative: client.head_object(
                Bucket=bucket,
                Key=f"{prefix}/{sample_root.name}/{relative}",
                ChecksumMode="ENABLED",
            )
            for relative in OUTPUT_FILES
        }
    for relative in OUTPUT_FILES:
        key = f"{prefix}/{sample_root.name}/{relative}"
        record = _verify_s3_object(
            client, bucket=bucket, key=key, path=sample_root / relative, head=inventory[relative]
        )
        records.append({"relative": f"{sample_root.name}/{relative}", **record})
    return {"resumed": resumed, "objects": records}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--s3-source", action="store_true")
    source.add_argument("--local-source", type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--destination-prefix")
    destination.add_argument("--local-output", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--receipt-output", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def full_receipt_accounting(
    manifest: dict[str, Any],
    *,
    attempted_count: int,
    completed: list[dict[str, Any]],
    failures: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconcile every structural candidate without treating failures as omissions."""
    processed_count = sum(not item["resumed"] for item in completed)
    skipped_count = sum(bool(item["resumed"]) for item in completed)
    if processed_count + skipped_count + len(failures) != attempted_count:
        raise RuntimeError("Full attempted-sample accounting does not reconcile")
    unattempted_count = len(manifest["samples"]) - attempted_count
    excluded_count = manifest["pre_generation_excluded_count"]
    generation_excluded_count = manifest["generation_excluded_count"]
    candidate_count = (
        processed_count
        + skipped_count
        + len(failures)
        + unattempted_count
        + excluded_count
        + generation_excluded_count
    )
    if candidate_count != manifest["source_candidate_count"]:
        raise RuntimeError("Full structural-candidate accounting does not reconcile")
    return {
        "status": "COMPLETE" if not failures and not unattempted_count else "INCOMPLETE",
        "source_candidate_count": manifest["source_candidate_count"],
        "manifest_sample_count": len(manifest["samples"]),
        "attempted_sample_count": attempted_count,
        "processed_sample_count": processed_count,
        "skipped_sample_count": skipped_count,
        "pre_generation_excluded_count": excluded_count,
        "pre_generation_exclusions": manifest["pre_generation_exclusions"],
        "generation_excluded_count": generation_excluded_count,
        "generation_exclusions": manifest["generation_exclusions"],
        "failed_sample_count": len(failures),
        "failures": failures,
        "unattempted_sample_count": unattempted_count,
        "candidate_accounting_count": candidate_count,
    }


def main() -> int:
    args = parse_args()
    if args.workers < 1 or args.workers > 16:
        raise ValueError("workers must be in [1, 16]")
    if len(args.pipeline_commit) != 40 or any(c not in "0123456789abcdef" for c in args.pipeline_commit):
        raise ValueError("pipeline-commit must be a full lowercase Git SHA")
    manifest = load_generation_manifest(args.manifest)
    if args.destination_prefix:
        if manifest["schema_version"] == SELECTION_SCHEMA and args.limit is not None:
            raise ValueError("Validation publication accepts only the complete formal manifest")
        if manifest["schema_version"] == FULL_MANIFEST_SCHEMA and args.receipt_output is None:
            raise ValueError("Full S3 publication requires a durable receipt output path")
        validate_destination_prefix(args.destination_prefix, manifest["schema_version"])
    samples = manifest["samples"]
    if args.limit is not None:
        if manifest["schema_version"] != FULL_MANIFEST_SCHEMA:
            raise ValueError("limit is available only for Full generation")
        if args.limit < 1 or args.limit > len(samples):
            raise ValueError("limit must select a non-empty manifest prefix")
        samples = samples[: args.limit]
    if args.local_output:
        args.local_output.mkdir(parents=True, exist_ok=True)

    client = None
    if args.s3_source or args.destination_prefix:
        import boto3
        client = boto3.Session(profile_name=args.aws_profile, region_name=args.region).client("s3")
    if args.destination_prefix:
        status = client.get_bucket_versioning(Bucket="__OMNI_RV2V_BUCKET__")
        if status.get("Status") != "Enabled":
            raise RuntimeError("__OMNI_RV2V_BUCKET__ bucket versioning must be enabled")

    def process(selected: dict[str, Any]) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="rv2v-task7-") as temporary:
            sample_root = Path(temporary) / selected["sample_id"]
            sample_root.mkdir()
            if args.s3_source:
                extract_from_s3(client, selected, sample_root)
            else:
                extract_from_local(args.local_source, selected, sample_root)
            metadata = build_sample_metadata(
                sample_root=sample_root, selected=selected, pipeline_commit=args.pipeline_commit
            )
            validation = validate_sample_directory(sample_root, expected_commit=args.pipeline_commit)
            if args.destination_prefix:
                output = publish_s3_sample(
                    client,
                    sample_root,
                    args.destination_prefix,
                    allow_partial_resume=manifest["schema_version"] == FULL_MANIFEST_SCHEMA,
                )
            else:
                output = install_local_sample(sample_root, args.local_output, args.pipeline_commit)
            return {
                "sample_id": selected["sample_id"],
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "strata": selected["strata"],
                "payload_object_count": validation["payload_object_count"],
                "payload_bytes": sum(item["bytes"] for item in output["objects"]),
                "resumed": output["resumed"],
                "objects": output["objects"],
            }

    completed = []
    failures = []
    is_full = manifest["schema_version"] == FULL_MANIFEST_SCHEMA
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        batch_size = args.workers * 4
        for offset in range(0, len(samples), batch_size):
            batch = samples[offset : offset + batch_size]
            futures = {executor.submit(process, selected): selected for selected in batch}
            for future in concurrent.futures.as_completed(futures):
                selected = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    if not is_full:
                        for pending in futures:
                            pending.cancel()
                        raise
                    failure = {
                        "sample_id": selected["sample_id"],
                        "source_sample_id": selected["source_sample_id"],
                        "error_type": type(error).__name__,
                        "error_message": str(error)[:1000],
                    }
                    failures.append(failure)
                    print(json.dumps({"event": "sample_failed", **failure}, sort_keys=True), flush=True)
                else:
                    completed.append(result)
                    print(json.dumps({"event": "sample_complete", **result}, sort_keys=True), flush=True)
    completed.sort(key=lambda item: item["sample_id"])
    failures.sort(key=lambda item: item["sample_id"])
    receipt = {
        "schema_version": FULL_GENERATION_RECEIPT_SCHEMA if is_full else GENERATION_RECEIPT_SCHEMA,
        "task": f"{TASK_ID}_{TASK_NAME}",
        "stage": (
            "full-generation" if is_full and args.destination_prefix
            else "local-full-preflight" if is_full
            else "gate-b-validation"
        ),
        "producing_commit": args.pipeline_commit,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "selection_manifest_sha256": sha256_file(args.manifest),
        "destination_prefix": args.destination_prefix,
        "sample_count": len(completed),
        "core_object_count": len(completed) * 4,
        "reference_object_count": len(completed),
        "payload_object_count": sum(item["payload_object_count"] for item in completed),
        "payload_bytes": sum(item["payload_bytes"] for item in completed),
        "resumed_sample_count": sum(bool(item["resumed"]) for item in completed),
        "samples": completed,
        "recorded_at_utc": utc_now(),
    }
    if is_full:
        receipt.update(full_receipt_accounting(
            manifest,
            attempted_count=len(samples),
            completed=completed,
            failures=failures,
        ))
    if args.receipt_output:
        args.receipt_output.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True))
    return 2 if is_full and failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
