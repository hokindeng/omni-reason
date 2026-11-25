#!/usr/bin/env python3
"""Generate canonical Task 88 RV2V Validation locally or create-only in S3."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import build_sample  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.config import REFERENCE_PATH  # noqa: E402
from src.source import (  # noqa: E402
    assert_s3_source_stable, destination_sample_id, download_s3_sample,
    list_local_sample_ids, list_s3_sample_ids, load_local_sample,
    load_selection_manifest, parse_s3_uri, selected_sample_ids, sha256_file,
)

OUTPUT_FILES = (
    "input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json", REFERENCE_PATH,
)


def file_digest(path: Path) -> str:
    return sha256_file(path)


def tree_identity(root: Path) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(root).as_posix(): {"bytes": path.stat().st_size, "sha256": file_digest(path)}
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def _missing_error(error: Exception) -> bool:
    return getattr(error, "response", {}).get("Error", {}).get("Code") in {
        "404", "NoSuchKey", "NotFound"
    }


def s3_inventory(client: Any, destination_prefix: str, sample_id: str) -> dict[str, dict[str, Any]]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    result = {}
    for filename in OUTPUT_FILES:
        key = f"{prefix}/{sample_id}/{filename}"
        try:
            head = client.head_object(Bucket=bucket, Key=key)
        except Exception as error:
            if _missing_error(error):
                continue
            raise
        result[filename] = {
            "key": key, "bytes": head["ContentLength"],
            "version_id": head.get("VersionId"), "etag": head["ETag"].strip('"'),
        }
    return result


def upload_or_resume(
    client: Any, sample_root: Path, source_identity: dict[str, Any], destination_prefix: str,
) -> dict[str, Any]:
    bucket, prefix = parse_s3_uri(destination_prefix)
    sample_id = sample_root.name
    inventory = s3_inventory(client, destination_prefix, sample_id)
    if inventory:
        if set(inventory) != set(OUTPUT_FILES):
            raise FileExistsError(f"partial destination sample cannot resume: {sample_id}")
        for filename in OUTPUT_FILES:
            expected = (sample_root / filename).read_bytes()
            observed = client.get_object(
                Bucket=bucket, Key=inventory[filename]["key"],
                VersionId=inventory[filename]["version_id"],
            )["Body"].read()
            if observed != expected:
                raise RuntimeError(f"completed destination differs: {sample_id}/{filename}")
        if "bucket" in source_identity:
            assert_s3_source_stable(client, source_identity)
        return {"resumed": True, "inventory": inventory}

    for filename in OUTPUT_FILES:
        payload = (sample_root / filename).read_bytes()
        content_type = {
            "input_video.mp4": "video/mp4", "target_video.mp4": "video/mp4",
            "prompt.txt": "text/plain; charset=utf-8", "metadata.json": "application/json",
            REFERENCE_PATH: "image/png",
        }[filename]
        client.put_object(
            Bucket=bucket, Key=f"{prefix}/{sample_id}/{filename}", Body=payload,
            ContentType=content_type, IfNoneMatch="*", ServerSideEncryption="AES256",
        )
    if "bucket" in source_identity:
        assert_s3_source_stable(client, source_identity)
    inventory = s3_inventory(client, destination_prefix, sample_id)
    if set(inventory) != set(OUTPUT_FILES):
        raise RuntimeError(f"destination inventory incomplete: {sample_id}")
    for filename in OUTPUT_FILES:
        payload = (sample_root / filename).read_bytes()
        observed = client.get_object(
            Bucket=bucket, Key=inventory[filename]["key"],
            VersionId=inventory[filename]["version_id"],
        )["Body"].read()
        if observed != payload:
            raise RuntimeError(f"destination readback differs: {sample_id}/{filename}")
    return {"resumed": False, "inventory": inventory}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-prefix")
    source.add_argument("--local-source", type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--destination-prefix")
    destination.add_argument("--local-output", type=Path)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if len(args.pipeline_commit) != 40 or any(c not in "0123456789abcdef" for c in args.pipeline_commit):
        raise ValueError("pipeline-commit must be a full lowercase Git SHA")
    manifest = load_selection_manifest(args.selection_manifest)
    selected = selected_sample_ids(manifest)

    s3 = None
    if args.source_prefix or args.destination_prefix:
        import boto3
        s3 = boto3.Session(profile_name=args.aws_profile, region_name=args.region).client("s3")
    available = (
        list_s3_sample_ids(s3, args.source_prefix)
        if args.source_prefix else list_local_sample_ids(args.local_source)
    )
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"selection contains unknown source samples: {unknown}")
    if args.local_output:
        args.local_output.mkdir(parents=True, exist_ok=True)

    def process(source_sample_id: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="rv2v-task88-") as temporary:
            temporary_root = Path(temporary)
            if args.source_prefix:
                source_directory, source_metadata, source_identity = download_s3_sample(
                    s3, args.source_prefix, source_sample_id, temporary_root / "source"
                )
            else:
                source_directory, source_metadata, source_identity = load_local_sample(
                    args.local_source, source_sample_id
                )
            sample_id = destination_sample_id(source_sample_id)
            sample_root = temporary_root / "output" / sample_id
            sample_root.mkdir(parents=True)
            metadata = build_sample(
                sample_root=sample_root, source_directory=source_directory,
                source_metadata=source_metadata, source_final_identity=source_identity,
                pipeline_commit=args.pipeline_commit,
            )
            validation = validate_sample_directory(sample_root, expected_commit=args.pipeline_commit)
            expected_tree = tree_identity(sample_root)
            if args.destination_prefix:
                upload = upload_or_resume(s3, sample_root, source_identity, args.destination_prefix)
                resumed = upload["resumed"]
                destination = args.destination_prefix.rstrip("/") + f"/{sample_id}/"
            else:
                destination_root = args.local_output / sample_id
                if destination_root.exists():
                    validate_sample_directory(destination_root, expected_commit=args.pipeline_commit)
                    if tree_identity(destination_root) != expected_tree:
                        raise FileExistsError(f"local destination differs: {destination_root}")
                    resumed = True
                else:
                    import shutil
                    shutil.copytree(sample_root, destination_root)
                    resumed = False
                destination = str(destination_root)
            return {
                "source_sample_id": source_sample_id, "sample_id": sample_id,
                "destination": destination, "resumed": resumed,
                "payload_object_count": validation["payload_object_count"],
                "payload_bytes": sum(item["bytes"] for item in expected_tree.values()),
                "tree_sha256": hashlib.sha256(json.dumps(expected_tree, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            }

    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(process, selected):
            completed.append(result)
            print(json.dumps({"event": "sample_complete", **result}, sort_keys=True), flush=True)
    summary = {
        "schema": "rv2v-task88-generation-summary/1",
        "pipeline_commit": args.pipeline_commit,
        "source_sample_count": len(available), "selected_sample_count": len(selected),
        "completed_sample_count": len(completed),
        "resumed_sample_count": sum(item["resumed"] for item in completed),
        "selection_manifest_sha256": sha256_file(args.selection_manifest),
        "payload_object_count": sum(item["payload_object_count"] for item in completed),
        "payload_bytes": sum(item["payload_bytes"] for item in completed),
        "samples": completed,
    }
    summary["summary_digest"] = hashlib.sha256(
        json.dumps(summary, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
