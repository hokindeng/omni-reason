#!/usr/bin/env python3
"""Index ReCo replace-subset tar members using only version-bound S3 header ranges."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import math
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import boto3
from botocore.config import Config


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET,
    CONFIG_KEY,
    EXPECTED_CONFIG_ROWS,
    EXPECTED_SRC_ARCHIVES,
    EXPECTED_TARGET_ARCHIVES,
    EXPECTED_UNIQUE_MEDIA_PAIRS,
    RAW_PREFIX,
    REGION,
    SOURCE_REVISION,
    SRC_ARCHIVE_PREFIX,
    TARGET_ARCHIVE_PREFIX,
)
from src.pipeline.inventory import canonical_digest  # noqa: E402


CLIENT_CONFIG = Config(
    connect_timeout=30,
    read_timeout=120,
    max_pool_connections=96,
    retries={"max_attempts": 10, "mode": "standard"},
)


def _client():
    return boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG)


def _read_range(client, *, key: str, version_id: str, start: int, size: int) -> bytes:
    last_error: Exception | None = None
    for attempt in range(8):
        body = None
        try:
            response = client.get_object(
                Bucket=BUCKET,
                Key=key,
                VersionId=version_id,
                Range=f"bytes={start}-{start + size - 1}",
            )
            body = response["Body"]
            payload = body.read()
            if len(payload) != size:
                raise OSError("short version-bound S3 range read")
            return payload
        except Exception as error:
            last_error = error
            if attempt + 1 < 8:
                time.sleep(min(0.25 * (2**attempt), 5.0))
        finally:
            if body is not None:
                body.close()
    raise RuntimeError(f"failed S3 range for {key} at {start}+{size}") from last_error


def _scan_archive(key: str) -> dict:
    client = _client()
    head = client.head_object(Bucket=BUCKET, Key=key)
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"versioned identity is absent for {key}")
    total = int(head["ContentLength"])
    offset = 0
    zero_blocks = 0
    headers = 0
    members = []
    while offset + 512 <= total:
        # ReCo writes one small PAX header immediately before each file header.
        # Reading three blocks together halves request count while still skipping payload bytes.
        read_size = min(1536, total - offset)
        payload = _read_range(
            client, key=key, version_id=version_id, start=offset, size=read_size
        )
        block = payload[:512]
        if block == b"\0" * 512:
            zero_blocks += 1
            if zero_blocks >= 2:
                break
            offset += 512
            continue
        zero_blocks = 0
        headers += 1
        try:
            info = tarfile.TarInfo.frombuf(
                block, encoding="utf-8", errors="surrogateescape"
            )
        except tarfile.HeaderError as error:
            raise ValueError(f"invalid tar header {key}@{offset}: {error}") from error
        header_offset = offset
        if info.type in {tarfile.XHDTYPE, tarfile.XGLTYPE}:
            next_header = offset + 512 + math.ceil(info.size / 512) * 512
            relative = next_header - offset
            if relative + 512 > len(payload):
                raise ValueError(f"PAX/file headers exceed coalesced read in {key}@{offset}")
            headers += 1
            try:
                info = tarfile.TarInfo.frombuf(
                    payload[relative : relative + 512],
                    encoding="utf-8",
                    errors="surrogateescape",
                )
            except tarfile.HeaderError as error:
                raise ValueError(
                    f"invalid post-PAX tar header {key}@{next_header}: {error}"
                ) from error
            header_offset = next_header
        if info.isfile() and info.name.lower().endswith(".mp4"):
            name = PurePosixPath(info.name).name
            if not name or not name.endswith(".mp4"):
                raise ValueError(f"invalid MP4 basename in {key}: {info.name!r}")
            members.append([name, header_offset + 512, int(info.size)])
        offset = header_offset + 512 + math.ceil(info.size / 512) * 512
    if zero_blocks < 2:
        raise ValueError(f"tar archive lacks two terminal zero blocks: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": head.get("ETag", "").strip('"'),
        "size": total,
        "header_count": headers,
        "members": members,
    }


def _list_tar_keys(client, prefix: str) -> list[str]:
    keys = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        keys.extend(
            item["Key"]
            for item in page.get("Contents", [])
            if item["Key"].endswith(".tar")
        )
    return sorted(keys)


def _config(client) -> tuple[dict, list[dict]]:
    head = client.head_object(Bucket=BUCKET, Key=CONFIG_KEY)
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError("Task 153 config lacks a VersionId")
    response = client.get_object(Bucket=BUCKET, Key=CONFIG_KEY, VersionId=version_id)
    body = response["Body"]
    try:
        payload = body.read()
    finally:
        body.close()
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) != EXPECTED_CONFIG_ROWS:
        raise ValueError("Task 153 config row count differs")
    return (
        {
            "key": CONFIG_KEY,
            "version_id": version_id,
            "etag": head.get("ETag", "").strip('"'),
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "row_count": len(rows),
        },
        rows,
    )


def _payload_sha(location: dict) -> str:
    client = _client()
    digest = hashlib.sha256()
    observed = 0
    while observed < location["size"]:
        size = min(8 * 1024 * 1024, location["size"] - observed)
        payload = _read_range(
            client,
            key=location["key"],
            version_id=location["version_id"],
            start=location["offset_data"] + observed,
            size=size,
        )
        digest.update(payload)
        observed += len(payload)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PIPELINE_ROOT / "verification" / "source_inventory.json.gz",
    )
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.workers <= 128:
        raise SystemExit("--workers must be between 1 and 128")
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")

    client = _client()
    src_keys = _list_tar_keys(client, SRC_ARCHIVE_PREFIX)
    target_keys = _list_tar_keys(client, TARGET_ARCHIVE_PREFIX)
    if len(src_keys) != EXPECTED_SRC_ARCHIVES:
        raise ValueError(f"expected {EXPECTED_SRC_ARCHIVES} src archives, found {len(src_keys)}")
    if len(target_keys) != EXPECTED_TARGET_ARCHIVES:
        raise ValueError(
            f"expected {EXPECTED_TARGET_ARCHIVES} target archives, found {len(target_keys)}"
        )
    keys = src_keys + target_keys
    scans = {}
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(_scan_archive, key): key for key in keys}
        for complete, future in enumerate(concurrent.futures.as_completed(future_map), 1):
            item = future.result()
            scans[item["key"]] = item
            if complete % 8 == 0 or complete == len(keys):
                print(
                    f"indexed {complete}/{len(keys)} archives in {time.time() - started:.1f}s",
                    flush=True,
                )

    ordered = [scans[key] for key in sorted(scans)]
    archive_index = {item["key"]: index for index, item in enumerate(ordered)}
    archives = [
        [item["key"], item["version_id"], item["etag"], item["size"]]
        for item in ordered
    ]
    by_role: dict[str, dict[str, list[dict]]] = {
        "source": defaultdict(list),
        "target": defaultdict(list),
    }
    for item in ordered:
        role = "source" if item["key"].startswith(SRC_ARCHIVE_PREFIX) else "target"
        for name, offset_data, size in item["members"]:
            by_role[role][name].append(
                {
                    "key": item["key"],
                    "version_id": item["version_id"],
                    "archive_index": archive_index[item["key"]],
                    "offset_data": offset_data,
                    "size": size,
                }
            )

    duplicate_hashes: dict[tuple[str, str], str] = {}
    duplicate_jobs = []
    for role, names in by_role.items():
        for name, locations in names.items():
            if len(locations) > 1:
                for location in locations:
                    duplicate_jobs.append((role, name, location))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, args.workers)) as pool:
        futures = {
            pool.submit(_payload_sha, location): (role, name)
            for role, name, location in duplicate_jobs
        }
        collected: dict[tuple[str, str], set[str]] = defaultdict(set)
        for future, identity in futures.items():
            collected[identity].add(future.result())
    for identity, hashes in collected.items():
        if len(hashes) != 1:
            raise ValueError(f"conflicting duplicate payloads: {identity}")
        duplicate_hashes[identity] = next(iter(hashes))

    config, rows = _config(client)
    triples = set()
    pairs = set()
    missing = Counter()
    for index, row in enumerate(rows):
        src = row["src_video"]
        target = row["tar_video"]
        prompt = row["instruction_final_refine"].strip()
        triple = (src, target, prompt)
        if not prompt or triple in triples:
            raise ValueError(f"empty prompt or duplicate triple at config row {index}")
        triples.add(triple)
        pairs.add((src, target))
        if PurePosixPath(src).name not in by_role["source"]:
            missing["source"] += 1
        if PurePosixPath(target).name not in by_role["target"]:
            missing["target"] += 1
    if missing:
        raise ValueError(f"Task 153 config has missing media: {dict(missing)}")
    if len(pairs) != EXPECTED_UNIQUE_MEDIA_PAIRS:
        raise ValueError("Task 153 unique media-pair count differs")

    def compact(role: str) -> list[list]:
        result = []
        for name in sorted(by_role[role]):
            sha = duplicate_hashes.get((role, name))
            for location in sorted(
                by_role[role][name], key=lambda item: (item["key"], item["offset_data"])
            ):
                result.append(
                    [
                        name,
                        location["archive_index"],
                        location["offset_data"],
                        location["size"],
                        sha,
                    ]
                )
        return result

    payload = {
        "schema_version": "task153-reco-source-inventory/1",
        "dataset": "HiDream-ai/ReCo-Data",
        "source_revision": SOURCE_REVISION,
        "bucket": BUCKET,
        "raw_prefix": RAW_PREFIX,
        "config": config,
        "archives": archives,
        "source_members": compact("source"),
        "target_members": compact("target"),
        "summary": {
            "archive_count": len(archives),
            "source_archive_count": len(src_keys),
            "target_archive_count": len(target_keys),
            "source_member_locations": sum(len(v) for v in by_role["source"].values()),
            "target_member_locations": sum(len(v) for v in by_role["target"].values()),
            "unique_source_members": len(by_role["source"]),
            "unique_target_members": len(by_role["target"]),
            "duplicate_source_names": sum(len(v) > 1 for v in by_role["source"].values()),
            "duplicate_target_names": sum(len(v) > 1 for v in by_role["target"].values()),
            "config_rows": len(rows),
            "unique_config_triples": len(triples),
            "unique_media_pairs": len(pairs),
        },
    }
    payload["inventory_digest"] = canonical_digest(payload)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    compressed = gzip.compress(encoded, compresslevel=9, mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(compressed)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "compressed_bytes": len(compressed),
                "inventory_digest": payload["inventory_digest"],
                **payload["summary"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
