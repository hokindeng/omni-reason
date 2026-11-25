#!/usr/bin/env python3
"""Create-only ingestion of the seven official MARS v1.0 files into Raw S3."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlencode

import boto3
from botocore.exceptions import ClientError

RECORD = "https://data.caltech.edu/records/7mh1s-yph35"
CONTENT_ROOT = "https://data.caltech.edu/api/records/7mh1s-yph35/files"
FILES = {
    "train.zip": (57_316_732_146, "7f7db823e7abb33958449f4071f56577"),
    "validation.zip": (33_770_429_880, "1d5f94e6ee086769ec4b23ff45b36ee0"),
    "test_1.zip": (26_569_765_058, "2c532163cffa26164e301246833ac444"),
    "test_2.zip": (17_231_607_156, "a88009a1bc3863886e3782c70c031afe"),
    "data_reader.py": (32_431, "8fa0960e7105e574a0e98d7d378e6792"),
    "metadata.xlsx": (16_391, "dee6289786194101a8660b2cfaccc077"),
    "seq_to_mp4.py": (1_819, "05a32cc1c591879a1511c10e1af37ae3"),
}
PART_SIZE = 128 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument(
        "--prefix",
        default=(
            "raw/taxonomy/"
            "Task_380_dyadic_mouse_social_behavior_role_visualization_data-pipeline/"
            "upstream/caltechdata-v1.0"
        ),
    )
    parser.add_argument("--only", choices=tuple(FILES))
    return parser.parse_args()


def hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def ensure_absent(s3, bucket: str, key: str) -> None:
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {
            "404",
            "NoSuchKey",
            "NotFound",
        }:
            return
        raise
    raise RuntimeError(f"create-only refusal: s3://{bucket}/{key} already exists")


def download(path: Path, name: str, expected_size: int, expected_md5: str) -> str:
    url = f"{CONTENT_ROOT}/{name}/content"
    if not path.exists() or path.stat().st_size != expected_size:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "12",
                "--retry-all-errors",
                "--continue-at",
                "-",
                "--output",
                str(path),
                url,
            ],
            check=True,
        )
    if path.stat().st_size != expected_size:
        raise RuntimeError(
            f"size mismatch for {name}: {path.stat().st_size} != {expected_size}"
        )
    actual_md5, actual_sha256 = hashes(path)
    if actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {name}: {actual_md5} != {expected_md5}")
    return actual_sha256


def upload_create_only(
    s3, path: Path, bucket: str, key: str, expected_md5: str, sha256: str
) -> dict[str, object]:
    ensure_absent(s3, bucket, key)
    metadata = {
        "source-record": RECORD,
        "source-md5": expected_md5,
        "source-sha256": sha256,
    }
    tagging = urlencode(
        {"Owner": "task-owner", "Task": "Task_380", "Stage": "Raw", "Source": "MARS"}
    )
    size = path.stat().st_size
    if size <= PART_SIZE:
        with path.open("rb") as stream:
            response = s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                ContentLength=size,
                ContentMD5=base64.b64encode(bytes.fromhex(expected_md5)).decode(
                    "ascii"
                ),
                IfNoneMatch="*",
                Metadata=metadata,
                Tagging=tagging,
            )
    else:
        created = s3.create_multipart_upload(
            Bucket=bucket, Key=key, Metadata=metadata, Tagging=tagging
        )
        upload_id = created["UploadId"]
        parts: list[dict[str, object]] = []
        try:
            with path.open("rb") as stream:
                part_number = 1
                while chunk := stream.read(PART_SIZE):
                    part = s3.upload_part(
                        Bucket=bucket,
                        Key=key,
                        UploadId=upload_id,
                        PartNumber=part_number,
                        Body=chunk,
                        ContentMD5=base64.b64encode(
                            hashlib.md5(chunk, usedforsecurity=False).digest()
                        ).decode("ascii"),
                    )
                    parts.append({"ETag": part["ETag"], "PartNumber": part_number})
                    part_number += 1
            ensure_absent(s3, bucket, key)
            response = s3.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                IfNoneMatch="*",
            )
        except Exception:
            s3.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
            raise
    version_id = response.get("VersionId")
    if not version_id:
        raise RuntimeError(f"missing VersionId after uploading {key}")
    head = s3.head_object(Bucket=bucket, Key=key, VersionId=version_id)
    if (
        head["ContentLength"] != size
        or head.get("Metadata", {}).get("source-sha256") != sha256
    ):
        raise RuntimeError(f"S3 HEAD verification failed for {key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": head["ETag"].strip('"'),
        "size": head["ContentLength"],
        "server_side_encryption": head.get("ServerSideEncryption"),
        "metadata": head.get("Metadata", {}),
    }


def verify_readback(
    s3, bucket: str, item: dict[str, object], md5: str, sha256: str
) -> None:
    body = s3.get_object(
        Bucket=bucket, Key=str(item["key"]), VersionId=str(item["version_id"])
    )["Body"]
    readback_md5 = hashlib.md5(usedforsecurity=False)
    readback_sha256 = hashlib.sha256()
    while chunk := body.read(8 * 1024 * 1024):
        readback_md5.update(chunk)
        readback_sha256.update(chunk)
    body.close()
    if readback_md5.hexdigest() != md5 or readback_sha256.hexdigest() != sha256:
        raise RuntimeError(f"immutable S3 readback mismatch for {item['key']}")
    item["readback_md5"] = readback_md5.hexdigest()
    item["readback_sha256"] = readback_sha256.hexdigest()
    item["verified"] = True


def main() -> None:
    args = parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)
    inventory_path = args.workdir / "raw_inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
    else:
        inventory = {
            "source_record": RECORD,
            "bucket": args.bucket,
            "prefix": args.prefix,
            "objects": [],
        }
    names = [args.only] if args.only else list(FILES)
    s3 = boto3.client("s3", region_name="us-east-2")
    for name in names:
        if any(item["name"] == name for item in inventory["objects"]):
            print(json.dumps({"name": name, "status": "already_verified"}), flush=True)
            continue
        expected_size, expected_md5 = FILES[name]
        path = args.workdir / name
        print(
            json.dumps({"name": name, "status": "downloading", "bytes": expected_size}),
            flush=True,
        )
        sha256 = download(path, name, expected_size, expected_md5)
        key = f"{args.prefix.rstrip('/')}/{name}"
        print(
            json.dumps({"name": name, "status": "uploading", "sha256": sha256}),
            flush=True,
        )
        item = upload_create_only(s3, path, args.bucket, key, expected_md5, sha256)
        verify_readback(s3, args.bucket, item, expected_md5, sha256)
        item.update(
            {"name": name, "source_size": expected_size, "source_md5": expected_md5}
        )
        inventory["objects"].append(item)
        temporary = inventory_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, inventory_path)
        print(
            json.dumps(
                {"name": name, "status": "verified", "version_id": item["version_id"]}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
