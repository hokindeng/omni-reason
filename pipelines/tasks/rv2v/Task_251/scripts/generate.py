#!/usr/bin/env python3
"""Generate Task 251 RV2V locally or by stable S3-to-S3 media copy."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import build_sidecars  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.config import REFERENCE_PATH  # noqa: E402
from src.source import (  # noqa: E402
    assert_s3_source_stable,
    download_s3_support,
    list_local_sample_ids,
    list_s3_sample_ids,
    load_selection_manifest,
    load_local_sample,
    parse_s3_uri,
    selected_sample_ids,
    sha256_file,
)


OUTPUT_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    REFERENCE_PATH,
)


def _head_if_exists(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except Exception as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def destination_inventory(
    client: Any,
    *,
    bucket: str,
    prefix: str,
    sample_id: str,
) -> dict[str, dict[str, Any]]:
    return {
        filename: head
        for filename in OUTPUT_FILES
        if (
            head := _head_if_exists(
                client,
                bucket,
                f"{prefix}/{sample_id}/{filename}",
            )
        )
        is not None
    }


def verify_completed_s3_sample(
    client: Any,
    *,
    sample_root: Path,
    source_identity: dict[str, Any],
    destination_prefix: str,
    inventory: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    sample_id = sample_root.name
    if set(inventory) != set(OUTPUT_FILES):
        raise FileExistsError(
            f"partial destination sample cannot resume: s3://{bucket}/{prefix}/{sample_id}/"
        )
    for filename in ("input_video.mp4", "target_video.mp4"):
        source = source_identity["objects"][filename]
        head = inventory[filename]
        if (
            head["ContentLength"] != source["bytes"]
            or head["ETag"].strip('"') != source["etag"]
        ):
            raise RuntimeError(f"completed destination media differs: {filename}")
    for filename in ("prompt.txt", REFERENCE_PATH, "metadata.json"):
        expected = (sample_root / filename).read_bytes()
        key = f"{prefix}/{sample_id}/{filename}"
        observed = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if observed != expected or inventory[filename]["ContentLength"] != len(expected):
            raise RuntimeError(f"completed destination sidecar differs: {filename}")
    assert_s3_source_stable(client, source_identity)
    return {
        "destination": destination_prefix.rstrip("/") + f"/{sample_id}/",
        "payload_object_count": len(OUTPUT_FILES),
        "payload_bytes": sum(head["ContentLength"] for head in inventory.values()),
        "resumed": True,
    }


def upload_s3_sample(
    client: Any,
    *,
    sample_root: Path,
    source_identity: dict[str, Any],
    destination_prefix: str,
) -> dict[str, Any]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    sample_id = sample_root.name
    inventory = destination_inventory(
        client,
        bucket=bucket,
        prefix=prefix,
        sample_id=sample_id,
    )
    if inventory:
        return verify_completed_s3_sample(
            client,
            sample_root=sample_root,
            source_identity=source_identity,
            destination_prefix=destination_prefix,
            inventory=inventory,
        )
    metadata_key = f"{prefix}/{sample_id}/metadata.json"

    source_bucket = source_identity["bucket"]
    for filename in ("input_video.mp4", "target_video.mp4"):
        source = source_identity["objects"][filename]
        destination_key = f"{prefix}/{sample_id}/{filename}"
        result = client.copy_object(
            Bucket=bucket,
            Key=destination_key,
            CopySource={"Bucket": source_bucket, "Key": source["key"]},
            CopySourceIfMatch=f'"{source["etag"]}"',
            ContentType="video/mp4",
            MetadataDirective="REPLACE",
        )
        head = client.head_object(Bucket=bucket, Key=destination_key)
        if head["ContentLength"] != source["bytes"]:
            raise RuntimeError(f"destination media byte count differs: {filename}")
        if result["CopyObjectResult"]["ETag"].strip('"') != source["etag"]:
            raise RuntimeError(f"destination media ETag differs: {filename}")

    for relative, content_type in (
        ("prompt.txt", "text/plain; charset=utf-8"),
        (REFERENCE_PATH, "image/png"),
    ):
        client.put_object(
            Bucket=bucket,
            Key=f"{prefix}/{sample_id}/{relative}",
            Body=(sample_root / relative).read_bytes(),
            ContentType=content_type,
        )

    assert_s3_source_stable(client, source_identity)
    metadata_bytes = (sample_root / "metadata.json").read_bytes()
    client.put_object(
        Bucket=bucket,
        Key=metadata_key,
        Body=metadata_bytes,
        ContentType="application/json",
        IfNoneMatch="*",
    )
    return {
        "destination": destination_prefix.rstrip("/") + f"/{sample_id}/",
        "payload_object_count": 5,
        "payload_bytes": (
            source_identity["objects"]["input_video.mp4"]["bytes"]
            + source_identity["objects"]["target_video.mp4"]["bytes"]
            + (sample_root / "prompt.txt").stat().st_size
            + (sample_root / REFERENCE_PATH).stat().st_size
            + len(metadata_bytes)
        ),
        "resumed": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-prefix")
    source.add_argument("--local-source", type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--destination-prefix")
    destination.add_argument("--local-output", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--limit", type=int)
    selection.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.limit is not None and args.limit <= 0) or args.workers <= 0 or args.offset < 0:
        raise ValueError("limit/workers must be positive and offset non-negative")
    if args.selection_manifest is not None and args.offset != 0:
        raise ValueError("offset cannot be combined with selection-manifest")
    if len(args.pipeline_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.pipeline_commit
    ):
        raise ValueError("pipeline-commit must be a full lowercase Git SHA")

    s3 = None
    if args.source_prefix or args.destination_prefix:
        import boto3

        session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
        s3 = session.client("s3")

    sample_ids = (
        list_s3_sample_ids(s3, args.source_prefix)
        if args.source_prefix
        else list_local_sample_ids(args.local_source)
    )
    if args.selection_manifest is not None:
        selection_manifest = load_selection_manifest(args.selection_manifest)
        selected = selected_sample_ids(selection_manifest)
        unknown = sorted(set(selected) - set(sample_ids))
        if unknown:
            raise ValueError(f"selection manifest contains unknown samples: {unknown}")
        selection_record = {
            "mode": "sealed-manifest",
            "manifest": str(args.selection_manifest),
            "manifest_sha256": sha256_file(args.selection_manifest),
            "policy": selection_manifest["selection_policy"],
        }
    else:
        selected = sample_ids[args.offset : args.offset + args.limit]
        if len(selected) != args.limit:
            raise ValueError(f"requested {args.limit} samples but selected {len(selected)}")
        selection_record = {
            "mode": "contiguous-source-order",
            "offset": args.offset,
            "limit": args.limit,
        }
    if args.local_output:
        args.local_output.mkdir(parents=True, exist_ok=True)

    def process(sample_id: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="rv2v-task251-") as temporary:
            temporary_root = Path(temporary)
            if args.source_prefix:
                source_metadata, source_identity, target_source = download_s3_support(
                    s3,
                    args.source_prefix,
                    sample_id,
                    temporary_root / "source",
                )
                source_directory = None
            else:
                source_directory, source_metadata, source_identity = load_local_sample(
                    args.local_source,
                    sample_id,
                )
                target_source = source_directory / "target_video.mp4"

            sample_root = temporary_root / "output" / sample_id
            sample_root.mkdir(parents=True)
            if source_directory is not None:
                shutil.copy2(
                    source_directory / "input_video.mp4",
                    sample_root / "input_video.mp4",
                )
                shutil.copy2(
                    source_directory / "target_video.mp4",
                    sample_root / "target_video.mp4",
                )
            metadata = build_sidecars(
                sample_root=sample_root,
                target_source=target_source,
                source_metadata=source_metadata,
                source_final_identity=source_identity,
                pipeline_commit=args.pipeline_commit,
            )

            if args.destination_prefix:
                upload = upload_s3_sample(
                    s3,
                    sample_root=sample_root,
                    source_identity=source_identity,
                    destination_prefix=args.destination_prefix,
                )
                destination = upload["destination"]
                payload_object_count = upload["payload_object_count"]
                payload_bytes = upload["payload_bytes"]
                resumed = upload["resumed"]
            else:
                validation = validate_sample_directory(
                    sample_root,
                    expected_commit=args.pipeline_commit,
                )
                for filename in ("input_video.mp4", "target_video.mp4"):
                    if (
                        sha256_file(sample_root / filename)
                        != source_identity["objects"][filename]["sha256"]
                    ):
                        raise RuntimeError(f"local media copy differs: {filename}")
                final_root = args.local_output / sample_id
                if final_root.exists():
                    raise FileExistsError(f"local destination exists: {final_root}")
                shutil.copytree(sample_root, final_root)
                destination = str(final_root)
                payload_object_count = validation["payload_object_count"]
                payload_bytes = sum(
                    path.stat().st_size
                    for path in final_root.rglob("*")
                    if path.is_file()
                )
                resumed = False

            result = {
                "sample_id": sample_id,
                "destination": destination,
                "payload_object_count": payload_object_count,
                "payload_bytes": payload_bytes,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "resumed": resumed,
            }
            print(json.dumps({"event": "sample_complete", **result}, sort_keys=True), flush=True)
            return result

    completed: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process, sample_id): sample_id for sample_id in selected}
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result())
    completed.sort(key=lambda item: item["sample_id"])
    print(
        json.dumps(
            {
                "schema": "rv2v-task251-generation-summary/3",
                "source_sample_count": len(sample_ids),
                "selected_sample_count": len(selected),
                "completed_sample_count": len(completed),
                "resumed_sample_count": sum(item["resumed"] for item in completed),
                "selection": selection_record,
                "payload_object_count": sum(
                    item["payload_object_count"] for item in completed
                ),
                "payload_bytes": sum(item["payload_bytes"] for item in completed),
                "samples": completed,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
