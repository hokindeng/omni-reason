#!/usr/bin/env python3
"""Create-only DexYCB Google Drive archive intake for Task_391 Raw S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_PREFIX, SUBJECTS, TASK_ID  # noqa: E402

DRIVE_IDS = {
    "20200709-subject-01": "1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk",
    "20200813-subject-02": "1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62",
    "20200820-subject-03": "1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq",
    "20200903-subject-04": "14up6qsTpvgEyqOQ5hir-QbjMB_dHfdpA",
    "20200908-subject-05": "1NBA_FPyGWOQF5-X9ueAat5g8lDMz-EmS",
    "20200918-subject-06": "1UWIN2-wOBZX2T0dkAi4ctAAW8KffkXMQ",
    "20200928-subject-07": "1oWEYD_o3PVh39pLzMlJcArkDtMj4nzI0",
    "20201002-subject-08": "1GTNZwhWbs7Mfez0krTgXwLPndvrw1Ztv",
    "20201015-subject-09": "1j0BLkaCjIuwjakmywKdOO9vynHTWR0UH",
    "20201022-subject-10": "1FvFlRfX-p5a5sAWoKEGc17zKJWwKaSB-",
}
BUCKET = "__OMNI_TV2V_BUCKET__"
KEY_PREFIX = RAW_PREFIX.removeprefix(f"s3://{BUCKET}/").rstrip("/")
PART_SIZE = 64 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def head_or_none(client: Any, key: str) -> dict[str, Any] | None:
    from botocore.exceptions import ClientError

    try:
        return client.head_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def download_archive(name: str, work_dir: Path) -> Path:
    import gdown

    final = work_dir / f"{name}.tar.gz"
    partial = work_dir / f".{name}.tar.gz.part"
    work_dir.mkdir(parents=True, exist_ok=True)
    if final.is_file():
        return final
    partial.unlink(missing_ok=True)
    result = gdown.download(
        id=DRIVE_IDS[name], output=str(partial), quiet=False, use_cookies=False
    )
    if result is None or not partial.is_file() or partial.stat().st_size <= 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Google Drive download failed for {name}")
    os.replace(partial, final)
    return final


def verify_existing(
    head: dict[str, Any], *, name: str, path: Path, digest: str
) -> dict[str, Any]:
    metadata = head.get("Metadata", {})
    if int(head["ContentLength"]) != path.stat().st_size:
        raise FileExistsError(f"existing Raw size collision for {name}")
    if head.get("ServerSideEncryption") != "AES256":
        raise FileExistsError(f"existing Raw encryption collision for {name}")
    if (
        metadata.get("sha256") != digest
        or metadata.get("google-drive-id") != DRIVE_IDS[name]
    ):
        raise FileExistsError(f"existing Raw provenance collision for {name}")
    return head


def upload_create_only(
    client: Any, *, name: str, path: Path, digest: str
) -> dict[str, Any]:
    key = f"{KEY_PREFIX}/payloads/archives/{name}.tar.gz"
    existing = head_or_none(client, key)
    if existing is not None:
        return verify_existing(existing, name=name, path=path, digest=digest)
    created = client.create_multipart_upload(
        Bucket=BUCKET,
        Key=key,
        ContentType="application/gzip",
        ServerSideEncryption="AES256",
        Metadata={
            "sha256": digest,
            "google-drive-id": DRIVE_IDS[name],
            "upstream-dataset": "DexYCB-20210415",
        },
        Tagging="Owner=task-owner&Task=Task_391",
    )
    upload_id = created["UploadId"]
    parts: list[dict[str, Any]] = []
    try:
        with path.open("rb") as handle:
            part_number = 1
            while True:
                payload = handle.read(PART_SIZE)
                if not payload:
                    break
                uploaded = client.upload_part(
                    Bucket=BUCKET,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_number,
                    Body=payload,
                )
                parts.append({"PartNumber": part_number, "ETag": uploaded["ETag"]})
                part_number += 1
        client.complete_multipart_upload(
            Bucket=BUCKET,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            IfNoneMatch="*",
        )
    except BaseException:
        client.abort_multipart_upload(Bucket=BUCKET, Key=key, UploadId=upload_id)
        raise
    head = client.head_object(Bucket=BUCKET, Key=key)
    return verify_existing(head, name=name, path=path, digest=digest)


def readback_sha256(client: Any, *, key: str, version_id: str) -> str:
    response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    for chunk in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify_tags(client: Any, *, key: str, version_id: str) -> None:
    response = client.get_object_tagging(
        Bucket=BUCKET, Key=key, VersionId=version_id
    )
    tags = {item["Key"]: item["Value"] for item in response.get("TagSet", [])}
    if tags != {"Owner": "task-owner", "Task": "Task_391"}:
        raise RuntimeError(f"exact-version tag readback mismatch: {key}")


def put_inventory(client: Any, records: list[dict[str, Any]]) -> tuple[str, str]:
    inventory = {
        "schema": "task-391-dexycb-raw-inventory/1",
        "dataset": "DexYCB-20210415",
        "upstream_page": "https://dex-ycb.github.io/",
        "license": "CC BY-NC 4.0",
        "raw_prefix": RAW_PREFIX + "/",
        "object_count": len(records),
        "total_bytes": sum(int(item["bytes"]) for item in records),
        "objects": sorted(records, key=lambda item: item["name"]),
    }
    payload = (
        json.dumps(inventory, ensure_ascii=False, sort_keys=True, indent=2).encode(
            "utf-8"
        )
        + b"\n"
    )
    digest = hashlib.sha256(payload).hexdigest()
    key = f"{KEY_PREFIX}/manifests/source-inventory/{digest}.json"
    existing = head_or_none(client, key)
    if existing is None:
        client.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=payload,
            ContentType="application/json",
            ServerSideEncryption="AES256",
            Metadata={"sha256": digest},
            Tagging="Owner=task-owner&Task=Task_391",
            IfNoneMatch="*",
        )
    else:
        arguments: dict[str, Any] = {"Bucket": BUCKET, "Key": key}
        if existing.get("VersionId"):
            arguments["VersionId"] = existing["VersionId"]
        if client.get_object(**arguments)["Body"].read() != payload:
            raise FileExistsError("content-addressed Raw inventory collision")
    final_head = client.head_object(Bucket=BUCKET, Key=key)
    if final_head.get("ServerSideEncryption") != "AES256":
        raise FileExistsError("Raw inventory encryption collision")
    inventory_version = str(final_head.get("VersionId", ""))
    if not inventory_version:
        raise RuntimeError("Raw inventory lacks VersionId")
    verify_tags(client, key=key, version_id=inventory_version)
    return f"s3://{BUCKET}/{key}", digest


def parse_names(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    if (
        not names
        or len(names) != len(set(names))
        or any(item not in SUBJECTS for item in names)
    ):
        raise argparse.ArgumentTypeError(
            "names must be unique official DexYCB subject archive stems"
        )
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", type=parse_names, default=(SUBJECTS[0],))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--keep-local", action="store_true")
    args = parser.parse_args()
    plan = {
        "schema": "task-391-dexycb-raw-intake-plan/1",
        "task": TASK_ID,
        "source": "https://dex-ycb.github.io/",
        "names": list(args.names),
        "estimated_compressed_gib": 12 * len(args.names),
        "destination_prefix": RAW_PREFIX + "/payloads/archives/",
        "mode": "create-only-aes256-multipart-plus-complete-versioned-readback",
        "apply": args.apply,
    }
    if not args.apply:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return

    import boto3

    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    client = session.client("s3", region_name="us-east-2")
    records: list[dict[str, Any]] = []
    for name in args.names:
        path = download_archive(name, args.work_dir)
        digest = sha256_file(path)
        head = upload_create_only(client, name=name, path=path, digest=digest)
        version_id = str(head.get("VersionId", ""))
        if not version_id:
            raise RuntimeError(f"Raw object lacks VersionId: {name}")
        key = f"{KEY_PREFIX}/payloads/archives/{name}.tar.gz"
        if readback_sha256(client, key=key, version_id=version_id) != digest:
            raise RuntimeError(f"complete exact-version readback mismatch: {name}")
        verify_tags(client, key=key, version_id=version_id)
        records.append(
            {
                "name": name,
                "google_drive_id": DRIVE_IDS[name],
                "s3_uri": f"s3://{BUCKET}/{key}",
                "version_id": version_id,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "etag": str(head.get("ETag", "")).strip('"'),
            }
        )
        if not args.keep_local:
            path.unlink()
    inventory_uri, inventory_sha256 = put_inventory(client, records)
    result = {
        **plan,
        "status": "PASS",
        "objects": records,
        "inventory_uri": inventory_uri,
        "inventory_sha256": inventory_sha256,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
