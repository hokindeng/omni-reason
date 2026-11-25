#!/usr/bin/env python3
"""Conditionally stage exact official YouTube-VIS files and provenance to Raw S3."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from urllib.parse import urlparse

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import RAW_S3_PREFIX  # noqa: E402


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Directory containing exact official downloaded files in upstream structure",
    )
    parser.add_argument(
        "--terms-file",
        type=Path,
        required=True,
        help="Unmodified official YouTube-VOS terms page copy",
    )
    parser.add_argument(
        "--download-record",
        type=Path,
        required=True,
        help="JSON recording actual channel, URL, version, and acquisition UTC date",
    )
    parser.add_argument("--raw-s3-prefix", default=RAW_S3_PREFIX)
    parser.add_argument("--aws-profile")
    parser.add_argument("--plan-output", type=Path)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def verify_full_readback(
    client: object,
    *,
    bucket: str,
    key: str,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    """Download the complete object in parallel, then hash the exact local bytes."""
    transfer = TransferConfig(
        multipart_threshold=8 * 1024 * 1024,
        multipart_chunksize=8 * 1024 * 1024,
        max_concurrency=32,
        use_threads=True,
    )
    with tempfile.TemporaryDirectory(prefix="task181-raw-readback-") as temp_dir:
        readback_path = Path(temp_dir) / "object"
        client.download_file(  # type: ignore[attr-defined]
            bucket,
            key,
            str(readback_path),
            Config=transfer,
        )
        observed_bytes = readback_path.stat().st_size
        observed_sha256 = sha256_file(readback_path)
    if observed_bytes != expected_bytes or observed_sha256 != expected_sha256:
        raise RuntimeError(f"Raw readback mismatch: s3://{bucket}/{key}")


def main() -> int:
    args = parse_args()
    source_root = args.source_root.resolve()
    terms_file = args.terms_file.resolve()
    download_record_path = args.download_record.resolve()
    if (
        not source_root.is_dir()
        or not terms_file.is_file()
        or not download_record_path.is_file()
    ):
        raise ValueError("source-root, terms-file, and download-record must exist")
    download_record = json.loads(download_record_path.read_text(encoding="utf-8"))
    required_record = {"channel", "url", "upstream_version", "downloaded_at_utc"}
    if not isinstance(download_record, dict) or set(download_record) != required_record:
        raise ValueError(
            "download-record must contain exactly channel, url, upstream_version, "
            "downloaded_at_utc"
        )
    if any(
        not isinstance(download_record[field], str) or not download_record[field]
        for field in required_record
    ):
        raise ValueError("Every download-record value must be a non-empty string")
    acquired_at = datetime.fromisoformat(
        str(download_record["downloaded_at_utc"]).replace("Z", "+00:00")
    )
    if acquired_at.tzinfo is None:
        raise ValueError("downloaded_at_utc must include a timezone")
    source_url = urlparse(str(download_record["url"]))
    if (
        source_url.scheme != "https"
        or not source_url.netloc
        or source_url.username is not None
        or source_url.password is not None
        or source_url.query
    ):
        raise ValueError(
            "download-record url must be a credential-free HTTPS page URL without a query"
        )
    files = tuple(sorted(path for path in source_root.rglob("*") if path.is_file()))
    if not files:
        raise ValueError("source-root is empty")
    standalone_instances = [path for path in files if path.name == "instances.json"]
    archives = [path for path in files if path.suffix.lower() == ".zip"]
    if not archives:
        raise ValueError("Official payload must contain at least one ZIP")
    annotation_locations = [
        path.relative_to(source_root).as_posix() for path in standalone_instances
    ]
    for archive in archives:
        try:
            with zipfile.ZipFile(archive) as opened:
                embedded = sorted(
                    info.filename
                    for info in opened.infolist()
                    if not info.is_dir()
                    and PurePosixPath(info.filename).name == "instances.json"
                )
        except zipfile.BadZipFile as error:
            raise ValueError(
                f"Official source ZIP is invalid: {archive.name}"
            ) from error
        annotation_locations.extend(
            f"{archive.relative_to(source_root).as_posix()}!/{name}"
            for name in embedded
        )
    if len(annotation_locations) != 1:
        raise ValueError(
            "Official payload must contain exactly one instances.json, either as an "
            f"exact source file or inside a ZIP; found {annotation_locations}"
        )
    parsed = urlparse(args.raw_s3_prefix.rstrip("/") + "/")
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("raw-s3-prefix must be an s3:// URI")
    bucket = parsed.netloc
    prefix = parsed.path.lstrip("/").rstrip("/")
    objects: list[dict[str, object]] = []
    local_by_key: dict[str, Path] = {}
    for path in files:
        relative = path.relative_to(source_root).as_posix()
        key = f"{prefix}/{relative}"
        objects.append(
            {
                "relative_path": relative,
                "key": key,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "role": "official-source",
            }
        )
        local_by_key[key] = path
    support = (
        (terms_file, f"{prefix}/terms/{terms_file.name}", "official-terms"),
        (
            download_record_path,
            f"{prefix}/audit/{download_record_path.name}",
            "download-record",
        ),
    )
    for path, key, role in support:
        objects.append(
            {
                "relative_path": None,
                "key": key,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "role": role,
            }
        )
        local_by_key[key] = path
    plan: dict[str, object] = {
        "schema": "task181-raw-stage-plan/1",
        "raw_s3_prefix": args.raw_s3_prefix.rstrip("/") + "/",
        "download_record": download_record,
        "annotation_location": annotation_locations[0],
        "object_count": len(objects) + 1,
        "payload_object_count": len(objects),
        "payload_bytes": sum(int(value["bytes"]) for value in objects),
        "objects": objects,
    }
    plan["inventory_sha256"] = hashlib.sha256(canonical_bytes(objects)).hexdigest()
    manifest_key = f"{prefix}/audit/raw_inventory.json"
    plan["manifest_key"] = manifest_key
    plan["plan_sha256"] = hashlib.sha256(canonical_bytes(plan)).hexdigest()
    if args.plan_output is not None:
        output = args.plan_output.resolve()
        payload = json.dumps(plan, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        if output.exists() and output.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different plan: {output}")
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(payload)
    if not args.apply:
        plan["status"] = "PLAN_ONLY_NO_S3_WRITE"
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
        return 0

    session = boto3.Session(profile_name=args.aws_profile)
    client = session.client("s3")
    versioning = client.get_bucket_versioning(Bucket=bucket).get("Status")
    if versioning != "Enabled":
        raise RuntimeError("Raw staging requires an S3 bucket with versioning enabled")

    uploaded: list[dict[str, object]] = []
    for item in objects:
        key = str(item["key"])
        checksum_b64 = base64.b64encode(bytes.fromhex(str(item["sha256"]))).decode(
            "ascii"
        )
        exists = False
        try:
            head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            exists = True
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {
                "404",
                "NoSuchKey",
                "NotFound",
            }:
                raise
        if exists:
            if int(head["ContentLength"]) != int(item["bytes"]):
                raise FileExistsError(
                    f"Existing Raw object size collision: s3://{bucket}/{key}"
                )
            try:
                verify_full_readback(
                    client,
                    bucket=bucket,
                    key=key,
                    expected_bytes=int(item["bytes"]),
                    expected_sha256=str(item["sha256"]),
                )
            except RuntimeError as error:
                raise FileExistsError(
                    f"Existing Raw object checksum collision: s3://{bucket}/{key}"
                ) from error
        else:
            client.upload_file(
                str(local_by_key[key]),
                bucket,
                key,
                ExtraArgs={
                    "ServerSideEncryption": "AES256",
                    "ChecksumAlgorithm": "SHA256",
                },
            )
            head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            if head.get("ChecksumType") == "FULL_OBJECT" and head.get(
                "ChecksumSHA256"
            ) not in {None, checksum_b64}:
                raise RuntimeError(f"S3 service checksum mismatch: s3://{bucket}/{key}")
            verify_full_readback(
                client,
                bucket=bucket,
                key=key,
                expected_bytes=int(item["bytes"]),
                expected_sha256=str(item["sha256"]),
            )
        uploaded.append(
            {
                "key": key,
                "bytes": item["bytes"],
                "sha256": item["sha256"],
                "version_id": head.get("VersionId"),
                "etag": str(head["ETag"]).strip('"'),
            }
        )

    completed = {
        "schema": "task181-raw-inventory/1",
        "raw_s3_prefix": plan["raw_s3_prefix"],
        "download_record": download_record,
        "annotation_location": plan["annotation_location"],
        "payload_object_count": plan["payload_object_count"],
        "payload_bytes": plan["payload_bytes"],
        "inventory_sha256": plan["inventory_sha256"],
        "objects": uploaded,
        "completed_at_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
    }
    try:
        existing_manifest = client.get_object(Bucket=bucket, Key=manifest_key)[
            "Body"
        ].read()
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {
            "404",
            "NoSuchKey",
            "NotFound",
        }:
            raise
        existing_manifest = None
    if existing_manifest is not None:
        existing_record = json.loads(existing_manifest)
        comparable_fields = (
            "schema",
            "raw_s3_prefix",
            "download_record",
            "annotation_location",
            "payload_object_count",
            "payload_bytes",
            "inventory_sha256",
            "objects",
        )
        if any(
            existing_record.get(field) != completed[field]
            for field in comparable_fields
        ):
            raise FileExistsError(
                f"Existing Raw manifest collision: s3://{bucket}/{manifest_key}"
            )
        print(
            json.dumps(
                {
                    "status": "RAW_ALREADY_STAGED_AND_VERIFIED",
                    "manifest": existing_record,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    completed_payload = (
        json.dumps(completed, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    client.put_object(
        Bucket=bucket,
        Key=manifest_key,
        Body=completed_payload,
        ServerSideEncryption="AES256",
        ChecksumAlgorithm="SHA256",
        ContentType="application/json",
    )
    verify_manifest = client.get_object(
        Bucket=bucket, Key=manifest_key, ChecksumMode="ENABLED"
    )["Body"].read()
    if verify_manifest != completed_payload:
        raise RuntimeError("Raw inventory manifest readback mismatch")
    print(
        json.dumps(
            {"status": "RAW_STAGED_AND_VERIFIED", "manifest": completed},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
