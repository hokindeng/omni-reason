"""Fail-if-exists staging of the frozen official Waymo subset to Task 252 Raw."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_S3_PREFIX
from src.pipeline.inventory import (
    Candidate,
    inventory_digest,
    load_inventory,
    verify_local_source,
)


def readback_sha256(body: object) -> str:
    digest = hashlib.sha256()
    while chunk := body.read(8 * 1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        parser.error("--workers must be between 1 and 8")

    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError

    candidates = load_inventory(args.source_inventory, require_complete_scope=True)
    bucket = "__OMNI_TV2V_BUCKET__"
    key_root = RAW_S3_PREFIX.removeprefix(f"s3://{bucket}/")
    inventory_bytes = args.source_inventory.read_bytes()
    inventory_file_sha256 = hashlib.sha256(inventory_bytes).hexdigest()
    inventory_payload = json.loads(inventory_bytes)
    logical_inventory_sha256 = inventory_digest(inventory_payload)
    inventory_key = (
        key_root + f"manifests/source-inventory-{logical_inventory_sha256}.json"
    )
    plan = {
        "status": "READY_TO_STAGE" if args.apply else "DRY_RUN",
        "destination": RAW_S3_PREFIX,
        "payload_object_count": len(candidates),
        "provenance_object_count": 1,
        "object_count": len(candidates) + 1,
        "payload_bytes": sum(candidate.size for candidate in candidates),
        "source_inventory_sha256": logical_inventory_sha256,
        "source_inventory_key": inventory_key,
    }
    if not args.apply:
        print(json.dumps(plan, indent=2))
        return 0

    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    s3 = session.client(
        "s3", config=Config(connect_timeout=30, read_timeout=900, retries={"max_attempts": 8})
    )
    versioning = s3.get_bucket_versioning(Bucket=bucket).get("Status")
    if versioning != "Enabled":
        raise SystemExit("Raw staging requires S3 bucket versioning")

    def verify_candidate(candidate: Candidate) -> tuple[int, Path]:
        try:
            return candidate.ordinal, verify_local_source(candidate, args.raw_root)
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(str(error)) from error

    if args.workers == 1:
        local_sources = dict(map(verify_candidate, candidates))
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            local_sources = dict(executor.map(verify_candidate, candidates))

    def stage_verified_object(
        *, local: Path, key: str, size: int, sha256: str, metadata: dict[str, str]
    ) -> dict[str, object]:
        head = None
        try:
            head = s3.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {
                "404",
                "NoSuchKey",
                "NotFound",
            }:
                raise
        if head is None:
            expected_checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
            with local.open("rb") as handle:
                response = s3.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=handle,
                    ContentLength=size,
                    ChecksumSHA256=expected_checksum,
                    ServerSideEncryption="AES256",
                    Metadata={"sha256": sha256, **metadata},
                    IfNoneMatch="*",
                )
            version_id = response.get("VersionId")
        else:
            expected_checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
            if (
                int(head.get("ContentLength", -1)) != size
                or head.get("Metadata", {}).get("sha256") != sha256
                or head.get("ServerSideEncryption") != "AES256"
                or head.get("ChecksumSHA256") != expected_checksum
            ):
                raise SystemExit(
                    f"Raw collision; existing object is not identical: s3://{bucket}/{key}"
                )
            version_id = head.get("VersionId")
        if not version_id:
            raise SystemExit(f"missing VersionId after staging: s3://{bucket}/{key}")
        remote = s3.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        if (
            remote.get("ServerSideEncryption") != "AES256"
            or remote.get("ChecksumSHA256") != expected_checksum
        ):
            remote["Body"].close()
            raise SystemExit(f"S3 encryption/checksum mismatch: s3://{bucket}/{key}")
        observed_sha256 = readback_sha256(remote["Body"])
        remote["Body"].close()
        if observed_sha256 != sha256:
            raise SystemExit(f"S3 full readback mismatch: s3://{bucket}/{key}")
        return {
            "key": key,
            "version_id": version_id,
            "bytes": size,
            "sha256": sha256,
        }

    inventory_object = stage_verified_object(
        local=args.source_inventory,
        key=inventory_key,
        size=len(inventory_bytes),
        sha256=inventory_file_sha256,
        metadata={"kind": "source-inventory", "upstream": "waymo-v1.4.3"},
    )
    def stage_candidate(candidate: Candidate) -> dict[str, object]:
        local = local_sources[candidate.ordinal]
        key = key_root + candidate.relative_path
        return stage_verified_object(
            local=local,
            key=key,
            size=candidate.size,
            sha256=candidate.sha256,
            metadata={"upstream": "waymo-v1.4.3"},
        )

    if args.workers == 1:
        staged_items = map(stage_candidate, candidates)
        objects = []
        for staged_count, item in enumerate(staged_items, start=1):
            objects.append(item)
            print(json.dumps({"staged_payload_objects": staged_count}), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            objects = []
            for staged_count, item in enumerate(
                executor.map(stage_candidate, candidates), start=1
            ):
                objects.append(item)
                print(json.dumps({"staged_payload_objects": staged_count}), flush=True)

    receipt = {
        "schema_version": "task252-raw-s3-receipt/1",
        "status": "PASS",
        "source_inventory_sha256": logical_inventory_sha256,
        "source_inventory_object": inventory_object,
        "s3_prefix": RAW_S3_PREFIX,
        "payload_object_count": len(objects),
        "provenance_object_count": 1,
        "object_count": len(objects) + 1,
        "payload_bytes": sum(item["bytes"] for item in objects),
        "total_bytes": sum(item["bytes"] for item in objects)
        + int(inventory_object["bytes"]),
        "objects": objects,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in receipt if key != "objects"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
