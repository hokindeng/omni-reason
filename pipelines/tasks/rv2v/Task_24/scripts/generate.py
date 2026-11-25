#!/usr/bin/env python3
"""Generate Task 24 formal Validation or Full samples locally or in versioned S3."""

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

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import build_sample  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.config import (  # noqa: E402
    FINAL_URI,
    FULL_SELECTION_SCHEMA,
    GENERATION_RECEIPT_SCHEMA,
    REFERENCE_PATH,
    SOURCE_INVENTORY_SHA256,
    TASK_NAME,
)
from src.source import (  # noqa: E402
    assert_source_stable,
    download_raw_provenance,
    download_source_object,
    frozen_maps,
    load_generation_manifest,
    parse_s3_uri,
    resolve_selected_source,
    selected_samples,
    sha256_file,
)


OUTPUT_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    REFERENCE_PATH,
    "metadata.json",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _not_found(error: Exception) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") in {
        "404",
        "NoSuchKey",
        "NotFound",
    }


def _head_if_exists(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(
            Bucket=bucket,
            Key=key,
            ChecksumMode="ENABLED",
        )
    except Exception as error:
        if _not_found(error):
            return None
        raise


def destination_inventory(
    client: Any,
    *,
    destination_prefix: str,
    sample_id: str,
) -> dict[str, dict[str, Any]]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    return {
        relative: head
        for relative in OUTPUT_FILES
        if (
            head := _head_if_exists(
                client,
                bucket,
                f"{prefix}/{sample_id}/{relative}",
            )
        )
        is not None
    }


def _stream_sha256(body: Any) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify_completed_s3_sample(
    client: Any,
    *,
    sample_root: Path,
    destination_prefix: str,
    inventory: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if set(inventory) != set(OUTPUT_FILES):
        raise FileExistsError(
            f"partial destination sample cannot resume: {destination_prefix}{sample_root.name}/"
        )
    bucket, prefix = parse_s3_uri(destination_prefix)
    records: list[dict[str, Any]] = []
    for relative in OUTPUT_FILES:
        expected_sha = sha256_file(sample_root / relative)
        expected_bytes = (sample_root / relative).stat().st_size
        head = inventory[relative]
        key = f"{prefix}/{sample_root.name}/{relative}"
        if (
            head["ContentLength"] != expected_bytes
            or head.get("Metadata", {}).get("sha256") != expected_sha
            or not head.get("ChecksumSHA256")
            or not head.get("VersionId")
            or head.get("ServerSideEncryption") != "AES256"
        ):
            raise RuntimeError(f"completed destination identity differs: {relative}")
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            ChecksumMode="ENABLED",
        )
        if (
            response.get("VersionId") != head["VersionId"]
            or response.get("ChecksumSHA256") != head["ChecksumSHA256"]
            or _stream_sha256(response["Body"]) != expected_sha
        ):
            raise RuntimeError(f"completed destination bytes differ: {relative}")
        records.append(
            {
                "relative": f"{sample_root.name}/{relative}",
                "bytes": expected_bytes,
                "sha256": expected_sha,
                "etag": head["ETag"],
                "checksum_sha256": head["ChecksumSHA256"],
                "version_id": head["VersionId"],
            }
        )
    return {
        "resumed": True,
        "objects": records,
        "payload_bytes": sum(item["bytes"] for item in records),
    }


def verify_existing_s3_objects(
    client: Any,
    *,
    sample_root: Path,
    destination_prefix: str,
    inventory: dict[str, dict[str, Any]],
) -> None:
    bucket, prefix = parse_s3_uri(destination_prefix)
    for relative, head in inventory.items():
        path = sample_root / relative
        expected_sha = sha256_file(path)
        key = f"{prefix}/{sample_root.name}/{relative}"
        if (
            head["ContentLength"] != path.stat().st_size
            or head.get("Metadata", {}).get("sha256") != expected_sha
            or not head.get("ChecksumSHA256")
            or not head.get("VersionId")
            or head.get("ServerSideEncryption") != "AES256"
        ):
            raise RuntimeError(f"partial destination identity differs: {relative}")
        response = client.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        if (
            response.get("VersionId") != head["VersionId"]
            or response.get("ChecksumSHA256") != head["ChecksumSHA256"]
            or _stream_sha256(response["Body"]) != expected_sha
        ):
            raise RuntimeError(f"partial destination bytes differ: {relative}")


def upload_s3_sample(
    client: Any,
    *,
    sample_root: Path,
    destination_prefix: str,
    allow_exact_partial_resume: bool = False,
) -> dict[str, Any]:
    inventory = destination_inventory(
        client,
        destination_prefix=destination_prefix,
        sample_id=sample_root.name,
    )
    if inventory:
        if set(inventory) == set(OUTPUT_FILES):
            return verify_completed_s3_sample(
                client,
                sample_root=sample_root,
                destination_prefix=destination_prefix,
                inventory=inventory,
            )
        if not allow_exact_partial_resume:
            raise FileExistsError(
                f"partial destination sample cannot resume: {destination_prefix}{sample_root.name}/"
            )
        verify_existing_s3_objects(
            client,
            sample_root=sample_root,
            destination_prefix=destination_prefix,
            inventory=inventory,
        )
    bucket, prefix = parse_s3_uri(destination_prefix)
    records: list[dict[str, Any]] = []
    for relative in OUTPUT_FILES:
        path = sample_root / relative
        digest = sha256_file(path)
        key = f"{prefix}/{sample_root.name}/{relative}"
        if relative in inventory:
            head = inventory[relative]
            records.append(
                {
                    "relative": f"{sample_root.name}/{relative}",
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "etag": head["ETag"],
                    "checksum_sha256": head["ChecksumSHA256"],
                    "version_id": head["VersionId"],
                }
            )
            continue
        content_type = mimetypes.guess_type(relative)[0] or "application/octet-stream"
        if relative == "metadata.json":
            content_type = "application/json"
        elif relative == "prompt.txt":
            content_type = "text/plain; charset=utf-8"
        with path.open("rb") as body:
            client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                Metadata={"sha256": digest},
                ChecksumAlgorithm="SHA256",
                IfNoneMatch="*",
            )
        head = client.head_object(
            Bucket=bucket,
            Key=key,
            ChecksumMode="ENABLED",
        )
        if (
            head["ContentLength"] != path.stat().st_size
            or head.get("Metadata", {}).get("sha256") != digest
            or not head.get("ChecksumSHA256")
            or not head.get("VersionId")
            or head.get("ServerSideEncryption") != "AES256"
        ):
            raise RuntimeError(f"post-upload identity differs: {relative}")
        records.append(
            {
                "relative": f"{sample_root.name}/{relative}",
                "bytes": path.stat().st_size,
                "sha256": digest,
                "etag": head["ETag"],
                "checksum_sha256": head["ChecksumSHA256"],
                "version_id": head["VersionId"],
            }
        )
    return {
        "resumed": bool(inventory),
        "objects": records,
        "payload_bytes": sum(item["bytes"] for item in records),
    }


def generation_stage(manifest: dict[str, Any]) -> str:
    if manifest["schema_version"] == FULL_SELECTION_SCHEMA:
        return "full-final"
    return "gate-b-validation"


def validate_destination_prefix(value: str, *, stage: str) -> None:
    bucket, prefix = parse_s3_uri(value)
    if stage == "full-final":
        expected_bucket, expected_prefix = parse_s3_uri(FINAL_URI)
        if bucket != expected_bucket or prefix != expected_prefix:
            raise ValueError("Full destination must be the canonical Task 24 Final prefix")
        return
    expected = f"validation/Task_24_{TASK_NAME}/runs/"
    parts = prefix.split("/")
    if (
        bucket != "__OMNI_RV2V_BUCKET__"
        or not prefix.startswith(expected)
        or len(parts) != 5
        or parts[-1] != "gate-b"
        or len(parts[-2]) != 64
        or any(character not in "0123456789abcdef" for character in parts[-2])
    ):
        raise ValueError("destination must be the canonical Task 24 Gate B run prefix")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-prefix", required=True)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--destination-prefix")
    destination.add_argument("--local-output", type=Path)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--receipt-output", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if len(args.pipeline_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.pipeline_commit
    ):
        raise ValueError("pipeline-commit must be a full lowercase Git SHA")
    if args.local_output:
        args.local_output.mkdir(parents=True, exist_ok=False)

    import boto3

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    client = session.client("s3")
    manifest = load_generation_manifest(args.selection_manifest)
    stage = generation_stage(manifest)
    if args.destination_prefix:
        validate_destination_prefix(args.destination_prefix, stage=stage)
    with tempfile.TemporaryDirectory(prefix="rv2v-task24-provenance-") as temporary:
        provenance = download_raw_provenance(
            client,
            args.raw_prefix,
            Path(temporary) / "provenance",
        )
        inventory, receipts = frozen_maps(
            provenance["source-inventory.jsonl"],
            provenance["mirror-receipts.jsonl"],
        )

        def process(selected: dict[str, Any]) -> dict[str, Any]:
            source_identity = resolve_selected_source(selected, inventory, receipts)
            assert_source_stable(client, source_identity)
            with tempfile.TemporaryDirectory(prefix="rv2v-task24-sample-") as sample_temp:
                sample_root = Path(sample_temp) / selected["sample_id"]
                sample_root.mkdir()
                download_source_object(
                    client,
                    source_identity["objects"]["input"],
                    sample_root / "input_video.mp4",
                )
                download_source_object(
                    client,
                    source_identity["objects"]["target"],
                    sample_root / "target_video.mp4",
                )
                metadata = build_sample(
                    sample_root=sample_root,
                    selected=selected,
                    source_identity=source_identity,
                    pipeline_commit=args.pipeline_commit,
                )
                validation = validate_sample_directory(
                    sample_root,
                    expected_commit=args.pipeline_commit,
                )
                assert_source_stable(client, source_identity)
                if args.destination_prefix:
                    output = upload_s3_sample(
                        client,
                        sample_root=sample_root,
                        destination_prefix=args.destination_prefix,
                        allow_exact_partial_resume=stage == "full-final",
                    )
                else:
                    destination = args.local_output / selected["sample_id"]
                    shutil.copytree(sample_root, destination)
                    output = {
                        "resumed": False,
                        "objects": [
                            {
                                "relative": f"{selected['sample_id']}/{relative}",
                                "bytes": (destination / relative).stat().st_size,
                                "sha256": sha256_file(destination / relative),
                                "etag": None,
                                "checksum_sha256": None,
                                "version_id": None,
                            }
                            for relative in OUTPUT_FILES
                        ],
                        "payload_bytes": sum(
                            path.stat().st_size
                            for path in destination.rglob("*")
                            if path.is_file()
                        ),
                    }
                result = {
                    "sample_id": selected["sample_id"],
                    "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                    "strata": selected["strata"],
                    "payload_object_count": validation["payload_object_count"],
                    "payload_bytes": output["payload_bytes"],
                    "resumed": output["resumed"],
                    "objects": output["objects"],
                }
                print(json.dumps({"event": "sample_complete", **result}, sort_keys=True), flush=True)
                return result

        completed: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process, item) for item in selected_samples(manifest)]
            for future in concurrent.futures.as_completed(futures):
                completed.append(future.result())
    completed.sort(key=lambda item: item["sample_id"])
    receipt = {
        "schema_version": GENERATION_RECEIPT_SCHEMA,
        "task": f"Task_24_{TASK_NAME}",
        "stage": stage,
        "producing_commit": args.pipeline_commit,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "selection_manifest_sha256": sha256_file(args.selection_manifest),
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
    if args.receipt_output:
        args.receipt_output.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_output.write_text(
            json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
