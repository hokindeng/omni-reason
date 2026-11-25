#!/usr/bin/env python3
"""Build one Task 349 ReCo family inventory from version-bound S3 ranges."""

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
from collections import defaultdict
from pathlib import Path, PurePosixPath

import boto3
from botocore.config import Config


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET,
    EXPECTED_RAW_BYTES,
    EXPECTED_RAW_OBJECTS,
    FAMILY_BY_NAME,
    RAW_PREFIX,
    REGION,
    SOURCE_REVISION,
)
from src.pipeline.inventory import canonical_digest  # noqa: E402
from src.pipeline.pair_policy import valid_pair  # noqa: E402
from src.pipeline.prompt_policy import normalize_prompt  # noqa: E402


CLIENT_CONFIG = Config(
    connect_timeout=30,
    read_timeout=120,
    max_pool_connections=256,
    retries={"max_attempts": 10, "mode": "standard"},
)
PROFILE: str | None = None


def _client():
    session = boto3.Session(profile_name=PROFILE, region_name=REGION)
    return session.client("s3", config=CLIENT_CONFIG)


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


def _parse_pax_payload(payload: bytes) -> dict[str, str]:
    """Parse POSIX PAX length-prefixed records strictly."""

    result: dict[str, str] = {}
    offset = 0
    while offset < len(payload):
        separator = payload.find(b" ", offset)
        if separator <= offset:
            raise ValueError("invalid PAX record length")
        try:
            length = int(payload[offset:separator])
        except ValueError as error:
            raise ValueError("invalid PAX record length digits") from error
        end = offset + length
        if length <= separator - offset + 2 or end > len(payload):
            raise ValueError("invalid PAX record bounds")
        record = payload[separator + 1 : end]
        if not record.endswith(b"\n") or b"=" not in record:
            raise ValueError("invalid PAX key/value record")
        key, value = record[:-1].split(b"=", 1)
        result[key.decode("utf-8")] = value.decode("utf-8")
        offset = end
    return result


def _scan_archive(key: str) -> dict[str, object]:
    client = _client()
    head = client.head_object(Bucket=BUCKET, Key=key)
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"version identity is absent for {key}")
    total = int(head["ContentLength"])
    offset = 0
    zero_blocks = 0
    members: list[list[object]] = []
    while offset + 512 <= total:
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
        try:
            info = tarfile.TarInfo.frombuf(
                block, encoding="utf-8", errors="surrogateescape"
            )
        except tarfile.HeaderError as error:
            raise ValueError(f"invalid tar header {key}@{offset}: {error}") from error
        header_offset = offset
        pax_fields: dict[str, str] = {}
        if info.type in {tarfile.XHDTYPE, tarfile.XGLTYPE}:
            next_header = offset + 512 + math.ceil(info.size / 512) * 512
            relative = next_header - offset
            if relative + 512 > len(payload):
                payload = _read_range(
                    client,
                    key=key,
                    version_id=version_id,
                    start=offset,
                    size=relative + 512,
                )
            pax_fields = _parse_pax_payload(payload[512 : 512 + info.size])
            info = tarfile.TarInfo.frombuf(
                payload[relative : relative + 512],
                encoding="utf-8",
                errors="surrogateescape",
            )
            header_offset = next_header
        logical_name = pax_fields.get("path", info.name)
        if info.isfile() and logical_name.lower().endswith(".mp4"):
            name = PurePosixPath(logical_name).name
            if not name or not name.endswith(".mp4"):
                raise ValueError(f"invalid MP4 basename in {key}: {logical_name!r}")
            members.append([name, header_offset + 512, int(info.size)])
        offset = header_offset + 512 + math.ceil(info.size / 512) * 512
    if zero_blocks < 2:
        raise ValueError(f"tar archive lacks two terminal zero blocks: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "etag": str(head.get("ETag", "")).strip('"'),
        "size": total,
        "members": members,
    }


def _list_tar_keys(client, prefix: str) -> list[str]:
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        keys.extend(
            item["Key"]
            for item in page.get("Contents", [])
            if item["Key"].endswith(".tar")
        )
    return sorted(keys)


def _read_config(client, key: str) -> tuple[dict[str, object], list[dict[str, str]]]:
    head = client.head_object(Bucket=BUCKET, Key=key)
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"config lacks VersionId: {key}")
    response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    body = response["Body"]
    try:
        payload = body.read()
    finally:
        body.close()
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise ValueError("config is not an array")
    return (
        {
            "key": key,
            "version_id": version_id,
            "etag": str(head.get("ETag", "")).strip('"'),
            "size": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "row_count": len(rows),
        },
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=tuple(FAMILY_BY_NAME))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--profile")
    args = parser.parse_args()
    if not 1 <= args.workers <= 256:
        parser.error("--workers must be between 1 and 256")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    global PROFILE
    PROFILE = args.profile
    family = FAMILY_BY_NAME[args.family]
    client = _client()

    raw_objects = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=RAW_PREFIX):
        raw_objects.extend(page.get("Contents", []))
    if (
        len(raw_objects) != EXPECTED_RAW_OBJECTS
        or sum(int(item["Size"]) for item in raw_objects) != EXPECTED_RAW_BYTES
    ):
        raise ValueError("complete ReCo Raw object/byte identity differs")

    source_keys = _list_tar_keys(client, family.source_archive_prefix)
    target_keys = _list_tar_keys(client, family.target_archive_prefix)
    if len(source_keys) != family.source_archives:
        raise ValueError(f"{family.name} source archive count differs")
    if len(target_keys) != family.target_archives:
        raise ValueError(f"{family.name} target archive count differs")
    keys = source_keys + target_keys
    scans: dict[str, dict[str, object]] = {}
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_scan_archive, key): key for key in keys}
        for complete, future in enumerate(concurrent.futures.as_completed(futures), 1):
            item = future.result()
            scans[str(item["key"])] = item
            if complete % 8 == 0 or complete == len(keys):
                print(
                    f"indexed {family.name} {complete}/{len(keys)} archives "
                    f"in {time.time() - started:.1f}s",
                    flush=True,
                )

    ordered = [scans[key] for key in sorted(scans)]
    archive_index = {str(item["key"]): index for index, item in enumerate(ordered)}
    archives = [
        [item["key"], item["version_id"], item["etag"], item["size"]]
        for item in ordered
    ]
    by_role: dict[str, dict[str, list[dict[str, object]]]] = {
        "source": defaultdict(list),
        "target": defaultdict(list),
    }
    for item in ordered:
        key = str(item["key"])
        role = "source" if key.startswith(family.source_archive_prefix) else "target"
        for name, offset_data, size in item["members"]:
            by_role[role][str(name)].append(
                {
                    "key": key,
                    "version_id": item["version_id"],
                    "archive_index": archive_index[key],
                    "offset_data": int(offset_data),
                    "size": int(size),
                }
            )

    # Publisher configs identify media by family/path basename, not by tar archive.
    # Repeated physical locations therefore do not represent additional candidates.
    # Choose one stable canonical location and fail if same-name byte sizes disagree;
    # do not spend hundreds of gigabytes asserting that unused copies are identical.
    canonical_by_role: dict[str, dict[str, list[dict[str, object]]]] = {
        "source": {},
        "target": {},
    }
    discarded_same_name_locations = {"source": 0, "target": 0}
    for role, names in by_role.items():
        for name, locations in names.items():
            ordered_locations = sorted(
                locations, key=lambda item: (item["key"], item["offset_data"])
            )
            if len({int(item["size"]) for item in ordered_locations}) != 1:
                raise ValueError(f"same-name {role} byte sizes disagree: {name}")
            canonical_by_role[role][name] = [ordered_locations[0]]
            discarded_same_name_locations[role] += len(ordered_locations) - 1

    config, rows = _read_config(client, family.config_key)
    if len(rows) != family.config_rows:
        raise ValueError(f"{family.name} config row count differs")
    eligible = 0
    pairs: set[bytes] = set()
    source_groups: set[bytes] = set()
    exclusions: list[int] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {
            "src_video",
            "tar_video",
            "instruction_final_refine",
        }:
            raise ValueError(f"invalid {family.name} config row {index}")
        source = row["src_video"]
        target = row["tar_video"]
        raw_prompt = row["instruction_final_refine"]
        if not all(isinstance(item, str) for item in (source, target, raw_prompt)):
            raise ValueError(f"non-string {family.name} config row {index}")
        if not valid_pair(family.name, source, target):
            raise ValueError(f"invalid {family.name} pair mapping at row {index}")
        normalized = normalize_prompt(raw_prompt)
        if normalized is None:
            exclusions.append(index)
            continue
        if PurePosixPath(source).name not in canonical_by_role["source"]:
            raise ValueError(f"missing {family.name} source at row {index}")
        if PurePosixPath(target).name not in canonical_by_role["target"]:
            raise ValueError(f"missing {family.name} target at row {index}")
        eligible += 1
        pairs.add(hashlib.sha256(f"{source}\0{target}".encode()).digest())
        source_groups.add(hashlib.sha256(PurePosixPath(source).stem.encode()).digest())
    exclusion_digest = hashlib.sha256(
        ",".join(str(index) for index in exclusions).encode("ascii")
    ).hexdigest()
    if (
        eligible != family.eligible_samples
        or len(pairs) != family.eligible_unique_pairs
        or len(source_groups) != family.eligible_source_groups
        or len(exclusions) != family.excluded_rows
        or exclusion_digest != family.excluded_indices_sha256
    ):
        raise ValueError(f"{family.name} frozen census differs during inventory")

    def compact(role: str) -> list[list[object]]:
        result = []
        for name in sorted(canonical_by_role[role]):
            for location in canonical_by_role[role][name]:
                result.append(
                    [
                        name,
                        location["archive_index"],
                        location["offset_data"],
                        location["size"],
                        None,
                    ]
                )
        return result

    payload = {
        "schema_version": "task349-reco-family-inventory/1",
        "dataset": "HiDream-ai/ReCo-Data",
        "source_revision": SOURCE_REVISION,
        "bucket": BUCKET,
        "raw_prefix": RAW_PREFIX,
        "family": family.name,
        "config": config,
        "archives": archives,
        "source_members": compact("source"),
        "target_members": compact("target"),
        "summary": {
            "raw_object_count": EXPECTED_RAW_OBJECTS,
            "raw_bytes": EXPECTED_RAW_BYTES,
            "source_archive_count": len(source_keys),
            "target_archive_count": len(target_keys),
            "source_member_locations": sum(len(v) for v in by_role["source"].values()),
            "target_member_locations": sum(len(v) for v in by_role["target"].values()),
            "unique_source_members": len(canonical_by_role["source"]),
            "unique_target_members": len(canonical_by_role["target"]),
            "canonical_source_members": len(canonical_by_role["source"]),
            "canonical_target_members": len(canonical_by_role["target"]),
            "discarded_same_name_source_locations": discarded_same_name_locations[
                "source"
            ],
            "discarded_same_name_target_locations": discarded_same_name_locations[
                "target"
            ],
            "eligible_samples": eligible,
            "eligible_unique_pairs": len(pairs),
            "eligible_source_groups": len(source_groups),
            "excluded_rows": len(exclusions),
            "excluded_indices_sha256": exclusion_digest,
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
