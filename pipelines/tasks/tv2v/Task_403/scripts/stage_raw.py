#!/usr/bin/env python3
"""Stage exact pinned publisher archives to Task 403 Raw with no overwrite."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from botocore.exceptions import ClientError


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLISHER_INVENTORY = PIPELINE_ROOT / "verification" / "publisher_inventory.json.gz"
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    DATASET,
    OWNER_TAG_VALUE,
    RAW_S3_URI,
    REGION,
    SOURCE_DATASET_REVISION,
)
from src.pipeline.inventory import (  # noqa: E402
    PublisherArchive,
    PublisherInventory,
    canonical_digest,
    expected_scene_keys,
    load_publisher_inventory,
)
from src.pipeline.source import make_s3_client, sha256_file  # noqa: E402


def scene_key(value: str) -> tuple[str, str]:
    parts = value.split("/")
    if len(parts) != 2 or (parts[0], parts[1]) not in set(expected_scene_keys()):
        raise argparse.ArgumentTypeError("must be a canonical PARTITION/SCENE_ID")
    return parts[0], parts[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publisher-inventory",
        type=Path,
        default=DEFAULT_PUBLISHER_INVENTORY,
    )
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scene", type=scene_key, action="append")
    selection.add_argument("--all-scenes", action="store_true")
    parser.add_argument("--raw-s3-prefix", default=RAW_S3_URI)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish-inventory", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--region", default=REGION)
    return parser.parse_args()


def parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("Raw S3 prefix must be an s3:// URI ending in /")
    return parsed.netloc, parsed.path.lstrip("/")


def download_publisher(archive: PublisherArchive, destination: Path) -> None:
    error: Exception | None = None
    for attempt in range(1, 6):
        try:
            request = urllib.request.Request(
                archive.url + "?download=true",
                headers={"User-Agent": "Task403-Raw-stager/1"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                with destination.open("xb") as output:
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            if destination.stat().st_size != archive.bytes or sha256_file(destination) != archive.sha256:
                raise ValueError(f"publisher download identity differs: {archive.url}")
            return
        except Exception as current:
            error = current
            if destination.exists():
                destination.unlink()
            if attempt < 5:
                time.sleep(min(5 * attempt, 20))
    assert error is not None
    raise error


def readback_sha256(client, *, bucket: str, key: str, version_id: str | None) -> tuple[int, str]:
    request: dict[str, str] = {"Bucket": bucket, "Key": key}
    if version_id:
        request["VersionId"] = version_id
    response = client.get_object(**request)
    body = response["Body"]
    digest = hashlib.sha256()
    size = 0
    try:
        for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    finally:
        body.close()
    return size, digest.hexdigest()


def publisher_metadata(expected_sha256: str) -> dict[str, str]:
    return {
        "sha256": expected_sha256,
        "publisher-revision": SOURCE_DATASET_REVISION,
        "publisher-dataset": DATASET,
    }


def verify_existing(
    client,
    *,
    archive: PublisherArchive,
    bucket: str,
    key: str,
) -> dict[str, object] | None:
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    version_id = head.get("VersionId")
    request: dict[str, str] = {"Bucket": bucket, "Key": key}
    if version_id:
        request["VersionId"] = version_id
    tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(**request)["TagSet"]
    }
    if (
        tags.get("Owner") != OWNER_TAG_VALUE
        or head.get("ServerSideEncryption") != "AES256"
        or int(head.get("ContentLength", -1)) != archive.bytes
        or head.get("Metadata", {}) != publisher_metadata(archive.sha256)
    ):
        raise ValueError(f"existing Raw S3 identity/policy differs: s3://{bucket}/{key}")
    size, digest = readback_sha256(
        client,
        bucket=bucket,
        key=key,
        version_id=version_id,
    )
    if size != archive.bytes or digest != archive.sha256:
        raise ValueError(f"existing Raw S3 readback differs: s3://{bucket}/{key}")
    return {
        "s3_uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "etag": str(head.get("ETag", "")).strip('"'),
        "bytes": size,
        "sha256": digest,
        "action": "verified-existing",
    }


def publish_file(
    client,
    *,
    path: Path,
    bucket: str,
    key: str,
    expected_sha256: str,
    extra_metadata: dict[str, str],
) -> dict[str, object]:
    metadata = {"sha256": expected_sha256, **extra_metadata}
    try:
        with path.open("rb") as handle:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ContentLength=path.stat().st_size,
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
                Metadata=metadata,
                Tagging=f"Owner={OWNER_TAG_VALUE}",
            )
        version_id = response.get("VersionId")
        action = "created"
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code not in {"PreconditionFailed", "412"}:
            raise
        head = client.head_object(Bucket=bucket, Key=key)
        version_id = head.get("VersionId")
        action = "verified-existing"
    request: dict[str, str] = {"Bucket": bucket, "Key": key}
    if version_id:
        request["VersionId"] = version_id
    head = client.head_object(**request)
    tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(**request)["TagSet"]
    }
    if (
        tags.get("Owner") != OWNER_TAG_VALUE
        or head.get("ServerSideEncryption") != "AES256"
        or int(head.get("ContentLength", -1)) != path.stat().st_size
        or head.get("Metadata", {}) != metadata
    ):
        raise ValueError(f"Raw S3 identity/policy differs: s3://{bucket}/{key}")
    size, digest = readback_sha256(
        client, bucket=bucket, key=key, version_id=version_id
    )
    if size != path.stat().st_size or digest != expected_sha256:
        raise ValueError(f"Raw S3 readback differs: s3://{bucket}/{key}")
    return {
        "s3_uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "etag": str(head.get("ETag", "")).strip('"'),
        "bytes": size,
        "sha256": digest,
        "action": action,
    }


def selected_keys(args: argparse.Namespace) -> tuple[tuple[str, str], ...]:
    canonical = expected_scene_keys()
    if args.all_scenes:
        return canonical
    assert args.scene is not None
    selected = set(args.scene)
    if len(selected) != len(args.scene):
        raise ValueError("--scene values must be unique")
    return tuple(key for key in canonical if key in selected)


def stage(
    publisher: PublisherInventory,
    keys: tuple[tuple[str, str], ...],
    *,
    client,
    bucket: str,
    prefix: str,
) -> dict[str, object]:
    scenes: list[dict[str, object]] = []
    for partition, scene_id in keys:
        scene = publisher.scene(partition, scene_id)
        archive_records: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory(prefix=f"task403-stage-{scene_id}-") as temporary:
            root = Path(temporary)
            for archive in scene.archives:
                path = root / archive.name
                key = f"{prefix}{partition}/{scene_id}/{archive.name}"
                published = verify_existing(
                    client,
                    archive=archive,
                    bucket=bucket,
                    key=key,
                )
                if published is None:
                    download_publisher(archive, path)
                    published = publish_file(
                        client,
                        path=path,
                        bucket=bucket,
                        key=key,
                        expected_sha256=archive.sha256,
                        extra_metadata={
                            "publisher-revision": SOURCE_DATASET_REVISION,
                            "publisher-dataset": DATASET,
                        },
                    )
                archive_records.append(
                    {
                        "name": archive.name,
                        "bytes": archive.bytes,
                        "sha256": archive.sha256,
                        "publisher_url": archive.url,
                        "s3_uri": published["s3_uri"],
                        "version_id": published["version_id"],
                        "etag": published["etag"],
                    }
                )
                print(
                    json.dumps(
                        {
                            "scene": f"{partition}/{scene_id}",
                            "archive": archive.name,
                            "action": published["action"],
                            "bytes": published["bytes"],
                        },
                        separators=(",", ":"),
                    ),
                    flush=True,
                )
        scenes.append(
            {
                "partition": partition,
                "scene_id": scene_id,
                "archives": archive_records,
            }
        )
    result: dict[str, object] = {
        "schema_version": "task403-staged-source-inventory/1",
        "dataset": DATASET,
        "revision": SOURCE_DATASET_REVISION,
        "publisher_inventory_sha256": publisher.digest,
        "raw_s3_prefix": RAW_S3_URI,
        "scene_count": len(scenes),
        "archive_count": sum(len(scene["archives"]) for scene in scenes),
        "archive_bytes": sum(
            archive["bytes"] for scene in scenes for archive in scene["archives"]
        ),
        "scenes": scenes,
        "inventory_sha256": "",
    }
    result["inventory_sha256"] = canonical_digest(result, "inventory_sha256")
    return result


def main() -> None:
    args = parse_args()
    if args.raw_s3_prefix != RAW_S3_URI:
        raise ValueError(f"Raw prefix must equal {RAW_S3_URI}")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite staged inventory: {args.output}")
    publisher = load_publisher_inventory(args.publisher_inventory)
    keys = selected_keys(args)
    bucket, prefix = parse_s3_prefix(args.raw_s3_prefix)
    client = make_s3_client(profile=args.profile, region=args.region)
    value = stage(publisher, keys, client=client, bucket=bucket, prefix=prefix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    file_sha256 = sha256_file(args.output)
    publication = None
    if args.publish_inventory:
        inventory_key = f"{prefix}inventories/{value['inventory_sha256']}.json"
        publication = publish_file(
            client,
            path=args.output,
            bucket=bucket,
            key=inventory_key,
            expected_sha256=file_sha256,
            extra_metadata={
                "logical-inventory-sha256": str(value["inventory_sha256"]),
                "publisher-revision": SOURCE_DATASET_REVISION,
            },
        )
    print(
        json.dumps(
            {
                "scene_count": value["scene_count"],
                "archive_count": value["archive_count"],
                "archive_bytes": value["archive_bytes"],
                "inventory_sha256": value["inventory_sha256"],
                "inventory_file_sha256": file_sha256,
                "inventory_publication": publication,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
