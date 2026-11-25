"""Safely stage and fully read back Task 252's canonical Final payload."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import validate_sample
from core.base import FILES
from src.pipeline.config import (
    EXPECTED_SOURCE_SCENES,
    PROMPT_BYTES,
    TASK,
    TASK_ID,
    TASK_NAME,
)

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
BUCKET = "__OMNI_TV2V_BUCKET__"
KEY_PREFIX = f"final/taxonomy/{TASK_ID}_{TASK_NAME}/"


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def current_objects(client: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=KEY_PREFIX):
        for item in page.get("Contents", []):
            result[item["Key"]] = item
    return result


def full_readback_sha256(body: Any) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    while block := body.read(8 * 1024 * 1024):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--profile")
    parser.add_argument("--validated-resume", action="store_true")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not DIGEST_RE.fullmatch(args.generation_run_id):
        parser.error("--generation-run-id must be a lowercase SHA-256")
    if not COMMIT_RE.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase Git SHA")

    sample_dirs = sorted(
        (
            path
            for path in args.samples_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        ),
        key=lambda path: path.name.encode("utf-8"),
    )
    if len(sample_dirs) != EXPECTED_SOURCE_SCENES:
        raise SystemExit(
            "Task 252 Final requires exactly "
            f"{EXPECTED_SOURCE_SCENES} sample directories"
        )
    expected: dict[str, dict[str, Any]] = {}
    fingerprints: set[str] = set()
    sources: set[str] = set()
    for ordinal, directory in enumerate(sample_dirs):
        expected_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        if directory.name != expected_id:
            raise SystemExit(f"Final sample ID sequence mismatch: {directory.name}")
        metadata = validate_sample(directory, args.expected_commit)
        if metadata["task"] != TASK:
            raise SystemExit(f"task identity mismatch: {directory.name}")
        if (directory / "prompt.txt").read_bytes() != PROMPT_BYTES:
            raise SystemExit(f"frozen Prompt mismatch: {directory.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in sources:
            raise SystemExit(f"duplicate Final identity or source: {directory.name}")
        fingerprints.add(fingerprint)
        sources.add(source_id)
        names = {path.name for path in directory.iterdir() if path.is_file()}
        if names != FILES:
            raise SystemExit(f"four-file contract mismatch: {directory.name}")
        for name in sorted(FILES):
            local = directory / name
            expected[f"{KEY_PREFIX}{directory.name}/{name}"] = {
                "local": local,
                "bytes": local.stat().st_size,
                "sha256": sha256_file(local),
            }

    logical_inventory = [
        {"key": key, "bytes": item["bytes"], "sha256": item["sha256"]}
        for key, item in sorted(
            expected.items(), key=lambda pair: pair[0].encode("utf-8")
        )
    ]
    payload_identity = canonical_sha256(logical_inventory)

    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    client = session.client(
        "s3",
        region_name=args.region,
        config=Config(
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 8, "mode": "standard"},
        ),
    )
    if client.get_bucket_versioning(Bucket=BUCKET).get("Status") != "Enabled":
        raise SystemExit("Final staging requires S3 bucket versioning")
    before = current_objects(client)
    if before and not args.validated_resume:
        raise SystemExit(
            "canonical Final prefix is non-empty; trusted validated-resume or repair is required"
        )
    if set(before) - set(expected):
        raise SystemExit("canonical Final prefix contains an unexpected object")

    if not args.apply:
        plan = {
            "schema_version": "task252-final-s3-plan/1",
            "status": (
                "EMPTY_CANONICAL_PREFIX"
                if not before
                else "VALIDATED_RESUME_PREFLIGHT_REQUIRED"
            ),
            "s3_prefix": f"s3://{BUCKET}/{KEY_PREFIX}",
            "generation_run_id": args.generation_run_id,
            "sample_count": len(sample_dirs),
            "payload_object_count": len(expected),
            "payload_bytes": sum(item["bytes"] for item in expected.values()),
            "payload_identity_sha256": payload_identity,
            "existing_object_count": len(before),
        }
        print(json.dumps(plan, indent=2))
        return 0

    # Before writing a validated resume, independently require every current
    # object to be an exact member of this run's immutable local inventory.
    for key in sorted(before, key=lambda value: value.encode("utf-8")):
        item = expected[key]
        checksum = base64.b64encode(bytes.fromhex(item["sha256"])).decode("ascii")
        head = client.head_object(Bucket=BUCKET, Key=key, ChecksumMode="ENABLED")
        if (
            int(head.get("ContentLength", -1)) != item["bytes"]
            or head.get("Metadata", {}).get("sha256") != item["sha256"]
            or head.get("Metadata", {}).get("generation-run-id")
            != args.generation_run_id
            or head.get("Metadata", {}).get("generation-commit")
            != args.expected_commit
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("ChecksumSHA256") != checksum
            or not head.get("VersionId")
        ):
            raise SystemExit(f"validated Final resume identity mismatch: {key}")

    objects = []
    for key in sorted(expected, key=lambda value: value.encode("utf-8")):
        item = expected[key]
        expected_checksum = base64.b64encode(
            bytes.fromhex(item["sha256"])
        ).decode("ascii")
        if key not in before:
            with item["local"].open("rb") as handle:
                try:
                    response = client.put_object(
                        Bucket=BUCKET,
                        Key=key,
                        Body=handle,
                        ContentLength=item["bytes"],
                        ChecksumSHA256=expected_checksum,
                        ServerSideEncryption="AES256",
                        Metadata={
                            "sha256": item["sha256"],
                            "task": TASK_ID.lower(),
                            "generation-run-id": args.generation_run_id,
                            "generation-commit": args.expected_commit,
                        },
                        IfNoneMatch="*",
                    )
                except ClientError as error:
                    if error.response.get("Error", {}).get("Code") in {
                        "PreconditionFailed",
                        "412",
                    }:
                        raise SystemExit(f"concurrent Final collision: {key}") from error
                    raise
            version_id = response.get("VersionId")
        else:
            version_id = None

        head = client.head_object(Bucket=BUCKET, Key=key, ChecksumMode="ENABLED")
        version_id = head.get("VersionId") or version_id
        if (
            int(head.get("ContentLength", -1)) != item["bytes"]
            or head.get("Metadata", {}).get("sha256") != item["sha256"]
            or head.get("Metadata", {}).get("generation-run-id")
            != args.generation_run_id
            or head.get("Metadata", {}).get("generation-commit")
            != args.expected_commit
            or head.get("ServerSideEncryption") != "AES256"
            or head.get("ChecksumSHA256") != expected_checksum
            or not version_id
        ):
            raise SystemExit(f"Final S3 identity mismatch: {key}")
        remote = client.get_object(
            Bucket=BUCKET,
            Key=key,
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        observed_bytes, observed_sha256 = full_readback_sha256(remote["Body"])
        remote["Body"].close()
        if observed_bytes != item["bytes"] or observed_sha256 != item["sha256"]:
            raise SystemExit(f"Final full readback mismatch: {key}")
        objects.append(
            {
                "key": key,
                "version_id": version_id,
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "checksum_sha256_base64": expected_checksum,
                "server_side_encryption": "AES256",
                "full_readback": "PASS",
            }
        )

    after = current_objects(client)
    if set(after) != set(expected):
        raise SystemExit("canonical Final key set changed during staging")
    version_inventory_sha256 = canonical_sha256(objects)
    receipt = {
        "schema_version": "task252-final-s3-receipt/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "generation_run_id": args.generation_run_id,
        "s3_prefix": f"s3://{BUCKET}/{KEY_PREFIX}",
        "sample_count": len(sample_dirs),
        "sample_ids": [path.name for path in sample_dirs],
        "unique_fingerprints": len(fingerprints),
        "unique_sources": len(sources),
        "payload_object_count": len(objects),
        "payload_bytes": sum(item["bytes"] for item in objects),
        "payload_identity_sha256": payload_identity,
        "version_inventory_sha256": version_inventory_sha256,
        "all_versioned": all(bool(item["version_id"]) for item in objects),
        "all_s3_sha256_checksums_present": True,
        "all_encrypted_aes256": True,
        "all_full_readbacks_match_local_sha256": True,
        "objects": objects,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in receipt.items() if key != "objects"},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
