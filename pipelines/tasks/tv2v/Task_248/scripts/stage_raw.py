#!/usr/bin/env python3
"""Plan or conditionally stage exact TAO train/val Raw files to canonical S3."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError
from PIL import Image


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_TRAIN_IMAGES,
    EXPECTED_VALIDATION_IMAGES,
    RAW_S3_PREFIX,
    TAO_HF_ARCHIVES,
    TAO_HF_REPOSITORY,
    TAO_HF_REVISION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.source import TAOSource  # noqa: E402


REQUIRED_RAW_FILES = (
    "annotations/README.md",
    "annotations/train_with_freeform.json",
    "annotations/validation_with_freeform.json",
    "annotations/checksums/train_checksums.json",
    "annotations/checksums/validation_checksums.json",
    "provenance/huggingface_files.json",
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def official_frame_contract(
    root: Path,
) -> dict[str, tuple[int, int, str | None]]:
    contract: dict[str, tuple[int, int, str | None]] = {}
    for split, expected_count in (
        ("train", EXPECTED_TRAIN_IMAGES),
        ("validation", EXPECTED_VALIDATION_IMAGES),
    ):
        annotation_path = root / "annotations" / f"{split}_with_freeform.json"
        checksum_path = root / "annotations" / "checksums" / f"{split}_checksums.json"
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
        images = annotation.get("images")
        if not isinstance(images, list) or len(images) != expected_count:
            raise ValueError(f"TAO {split} official image count is not frozen v1.2")
        expected_prefix = "train/" if split == "train" else "val/"
        for image in images:
            file_name = image.get("file_name")
            file_path = PurePosixPath(file_name) if isinstance(file_name, str) else None
            width = image.get("width")
            height = image.get("height")
            if (
                file_path is None
                or file_path.is_absolute()
                or ".." in file_path.parts
                or not file_name.startswith(expected_prefix)
                or not file_name.endswith(".jpg")
                or not isinstance(width, int)
                or not isinstance(height, int)
                or min(width, height) <= 0
            ):
                raise ValueError(f"Malformed TAO {split} official image record")
            key = f"frames/{file_name}"
            if key in contract:
                raise ValueError(f"Duplicate official TAO frame path: {key}")
            video_name, frame_name = file_name.rsplit("/", 1)
            md5 = checksums.get(video_name, {}).get(frame_name)
            if md5 is not None and (
                not isinstance(md5, str)
                or len(md5) != 32
                or any(character not in "0123456789abcdef" for character in md5)
            ):
                raise ValueError(f"Malformed official TAO checksum for {file_name}")
            contract[key] = (width, height, md5)
    return contract


def validate_upstream_manifest(root: Path) -> str:
    path = root / "provenance" / "huggingface_files.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or set(manifest) != {
        "schema_version",
        "repository",
        "repository_type",
        "revision",
        "gated_access",
        "local_archive_verification",
        "files",
        "file_count",
        "total_bytes",
        "manifest_digest_sha256",
    }:
        raise ValueError("Upstream archive manifest has unexpected fields")
    expected_digest = manifest.get("manifest_digest_sha256")
    if not isinstance(expected_digest, str) or len(expected_digest) != 64:
        raise ValueError("Upstream archive manifest digest is missing")
    digest_payload = dict(manifest)
    digest_payload.pop("manifest_digest_sha256", None)
    if hashlib.sha256(canonical_bytes(digest_payload)).hexdigest() != expected_digest:
        raise ValueError("Upstream archive manifest digest does not match")
    if (
        manifest.get("schema_version") != "task-248-upstream-archive-manifest/1"
        or manifest.get("repository") != TAO_HF_REPOSITORY
        or manifest.get("repository_type") != "dataset"
        or manifest.get("revision") != TAO_HF_REVISION
        or manifest.get("gated_access") is not True
        or manifest.get("local_archive_verification")
        != "official-hf-download+size+sha256-frozen"
        or manifest.get("file_count") != len(TAO_HF_ARCHIVES)
        or manifest.get("total_bytes") != sum(TAO_HF_ARCHIVES.values())
    ):
        raise ValueError("Upstream archive manifest identity is not frozen Task 248")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("Upstream archive manifest files are malformed")
    observed_sizes: dict[str, int] = {}
    for item in files:
        if not isinstance(item, dict) or set(item) != {
            "path",
            "size_bytes",
            "archive_sha256",
        }:
            raise ValueError("Upstream archive record has unexpected fields")
        archive_path = item["path"]
        size = item["size_bytes"]
        sha256 = item["archive_sha256"]
        if (
            not isinstance(archive_path, str)
            or archive_path in observed_sizes
            or not isinstance(size, int)
            or not isinstance(sha256, str)
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError("Upstream archive record is malformed or duplicate")
        observed_sizes[archive_path] = size
    if observed_sizes != TAO_HF_ARCHIVES:
        raise ValueError("Upstream archive manifest file set/size is not frozen")
    return expected_digest


def inspect_file(
    root: Path,
    path: Path,
    frame_contract: dict[str, tuple[int, int, str | None]],
) -> str:
    payload = path.read_bytes()
    relative = path.relative_to(root).as_posix()
    expected_frame = frame_contract.get(relative)
    if expected_frame is not None:
        width, height, expected_md5 = expected_frame
        with Image.open(path) as image:
            image.load()
            if image.format != "JPEG":
                raise ValueError(f"Official frame is not a JPEG: {relative}")
            if image.size != (width, height):
                raise ValueError(f"Official frame geometry mismatch: {relative}")
        if expected_md5 is not None:
            digest = hashlib.md5(payload, usedforsecurity=False).hexdigest()
            if digest != expected_md5:
                raise ValueError(f"Official TAO MD5 mismatch: {relative}")
    return hashlib.sha256(payload).hexdigest()


def write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.write_bytes(payload)


def discover(
    root: Path,
    frame_contract: dict[str, tuple[int, int, str | None]],
) -> tuple[Path, ...]:
    paths: list[Path] = []
    for relative in REQUIRED_RAW_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required Raw source file is missing: {path}")
        paths.append(path)
    for relative in ("annotations/video-lists", "provenance"):
        directory = root / relative
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Required Raw source directory is missing: {directory}"
            )
        paths.extend(
            path
            for path in directory.rglob("*")
            if path.is_file() and path not in paths
        )
    frames_root = root / "frames"
    for split in ("train", "val"):
        split_root = frames_root / split
        if not split_root.is_dir():
            raise FileNotFoundError(
                f"Required TAO frame split is missing: {split_root}"
            )
        frame_files = [path for path in split_root.rglob("*") if path.is_file()]
        unexpected = [path for path in frame_files if path.suffix != ".jpg"]
        if unexpected:
            raise ValueError(f"Unexpected file under TAO frames: {unexpected[0]}")
        paths.extend(frame_files)
    relative_names = [path.relative_to(root).as_posix() for path in paths]
    if len(relative_names) != len(set(relative_names)):
        raise ValueError("Raw discovery produced duplicate relative paths")
    if any(
        name.startswith("frames/test/")
        or "/test/" in name
        or "test_without_annotations" in name
        for name in relative_names
    ):
        raise ValueError("Task 248 Raw discovery must exclude TAO test data")
    observed_frames = {name for name in relative_names if name.startswith("frames/")}
    expected_frames = set(frame_contract)
    if observed_frames != expected_frames:
        missing = sorted(expected_frames - observed_frames)[:5]
        extra = sorted(observed_frames - expected_frames)[:5]
        raise ValueError(
            "Extracted frame set does not exactly match official train+validation: "
            f"missing={missing}, extra={extra}"
        )
    return tuple(sorted(paths, key=lambda path: path.relative_to(root).as_posix()))


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("S3 URI is malformed")
    return parsed.netloc, parsed.path.strip("/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--raw-s3-prefix", default=RAW_S3_PREFIX)
    parser.add_argument("--aws-profile")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--verify-readback", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.raw_s3_prefix.rstrip("/") != RAW_S3_PREFIX:
        parser.error(f"Raw writes are limited to {RAW_S3_PREFIX}")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.verify_readback and not args.apply:
        parser.error("--verify-readback requires --apply")

    root = args.raw_root.resolve()
    upstream_manifest_digest = validate_upstream_manifest(root)
    annotation_source = TAOSource(
        raw_root=root,
        raw_s3_prefix=None,
        aws_profile=None,
        source_inventory=None,
        require_official_counts=True,
    )
    annotation_source.candidates()
    annotation_audit = annotation_source.inventory_report()
    frame_contract = official_frame_contract(root)
    files = discover(root, frame_contract)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        digests = list(
            pool.map(
                lambda path: inspect_file(root, path, frame_contract),
                files,
            )
        )
    local_records = [
        {
            "key": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": digest,
            "path": path,
        }
        for path, digest in zip(files, digests, strict=True)
    ]
    report: dict[str, Any] = {
        "schema_version": "task-248-raw-staging-report/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "raw_s3_prefix": RAW_S3_PREFIX,
        "apply": args.apply,
        "verify_readback": args.verify_readback,
        "annotation_structural_audit_digest_sha256": annotation_audit[
            "structural_audit_digest_sha256"
        ],
        "official_frame_count": len(frame_contract),
        "official_frame_with_upstream_md5_count": sum(
            record[2] is not None for record in frame_contract.values()
        ),
        "upstream_archive_manifest_digest_sha256": upstream_manifest_digest,
        "payload_object_count": len(local_records),
        "payload_bytes": sum(item["size_bytes"] for item in local_records),
        "uploaded": 0,
        "verified_existing": 0,
        "objects": [],
    }
    if not args.apply:
        report["plan_digest_sha256"] = hashlib.sha256(
            canonical_bytes(
                [
                    {key: value for key, value in item.items() if key != "path"}
                    for item in local_records
                ]
            )
        ).hexdigest()
        payload = (
            json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        )
        write_same_or_fail(args.report.resolve(), payload)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0

    bucket, prefix = parse_s3(RAW_S3_PREFIX)
    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    client = session.client("s3", region_name="us-east-2")

    def upload(item: dict[str, Any]) -> dict[str, Any]:
        key = f"{prefix}/{item['key']}"
        payload = item["path"].read_bytes()
        expected_sha = item["sha256"]
        checksum_b64 = base64.b64encode(bytes.fromhex(expected_sha)).decode("ascii")
        status = "uploaded"
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=payload,
                IfNoneMatch="*",
                ChecksumSHA256=checksum_b64,
                ServerSideEncryption="AES256",
                Metadata={"sha256": expected_sha},
                ContentType=(
                    "image/jpeg"
                    if item["key"].endswith(".jpg")
                    else "application/json"
                    if item["key"].endswith(".json")
                    else "text/plain; charset=utf-8"
                ),
            )
            version_id = response.get("VersionId")
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            status_code = error.response.get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            )
            if code not in {
                "PreconditionFailed",
                "ConditionalRequestConflict",
            } and status_code not in {409, 412}:
                raise
            existing = client.get_object(Bucket=bucket, Key=key)
            existing_payload = existing["Body"].read()
            if existing_payload != payload:
                raise FileExistsError(
                    f"Refusing to overwrite different S3 object: {key}"
                )
            if hashlib.sha256(existing_payload).hexdigest() != expected_sha:
                raise ValueError(f"Existing S3 SHA-256 mismatch: {key}")
            version_id = existing.get("VersionId")
            status = "verified-existing"
        if not version_id:
            head = client.head_object(Bucket=bucket, Key=key)
            version_id = head.get("VersionId")
        if not version_id:
            raise ValueError(f"S3 VersionId is missing for {key}")
        if args.verify_readback:
            observed = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
            observed_payload = observed["Body"].read()
            if observed_payload != payload:
                raise ValueError(f"Exact-VersionId readback mismatch: {key}")
        return {
            "key": item["key"],
            "size_bytes": item["size_bytes"],
            "sha256": expected_sha,
            "version_id": version_id,
            "status": status,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        uploaded_records = list(pool.map(upload, local_records))
    uploaded_records.sort(key=lambda item: item["key"])
    report["uploaded"] = sum(item["status"] == "uploaded" for item in uploaded_records)
    report["verified_existing"] = sum(
        item["status"] == "verified-existing" for item in uploaded_records
    )
    report["objects"] = uploaded_records

    inventory = {
        "schema_version": "task-248-source-inventory/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "raw_s3_prefix": RAW_S3_PREFIX,
        "objects": [
            {key: item[key] for key in ("key", "size_bytes", "sha256", "version_id")}
            for item in uploaded_records
        ],
    }
    inventory_digest = hashlib.sha256(canonical_bytes(inventory)).hexdigest()
    inventory["inventory_digest_sha256"] = inventory_digest
    inventory_payload = (
        json.dumps(inventory, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    inventory_relative_key = f"_SOURCE_INVENTORY.{inventory_digest}.json"
    inventory_key = f"{prefix}/{inventory_relative_key}"
    try:
        response = client.put_object(
            Bucket=bucket,
            Key=inventory_key,
            Body=inventory_payload,
            IfNoneMatch="*",
            ChecksumSHA256=base64.b64encode(
                hashlib.sha256(inventory_payload).digest()
            ).decode("ascii"),
            ServerSideEncryption="AES256",
            Metadata={"sha256": hashlib.sha256(inventory_payload).hexdigest()},
            ContentType="application/json",
        )
        inventory_version_id = response.get("VersionId")
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        status_code = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code not in {
            "PreconditionFailed",
            "ConditionalRequestConflict",
        } and status_code not in {409, 412}:
            raise
        existing = client.get_object(Bucket=bucket, Key=inventory_key)
        if existing["Body"].read() != inventory_payload:
            raise FileExistsError("Content-addressed source inventory collision")
        inventory_version_id = existing.get("VersionId")
    if not inventory_version_id:
        inventory_version_id = client.head_object(Bucket=bucket, Key=inventory_key).get(
            "VersionId"
        )
    report["inventory"] = {
        "key": inventory_relative_key,
        "version_id": inventory_version_id,
        "inventory_digest_sha256": inventory_digest,
        "file_sha256": hashlib.sha256(inventory_payload).hexdigest(),
        "size_bytes": len(inventory_payload),
    }
    report["result"] = "PASS"
    report_payload = (
        json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    write_same_or_fail(args.report.resolve(), report_payload)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
