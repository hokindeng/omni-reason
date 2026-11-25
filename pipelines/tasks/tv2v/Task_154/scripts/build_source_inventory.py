#!/usr/bin/env python3
"""Index ReCo style-subset tar members using version-bound S3 reads."""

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
    EXPECTED_UNIQUE_SOURCE_MEMBERS,
    EXPECTED_UNIQUE_TARGET_MEMBERS,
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


def _parse_pax(payload: bytes, *, key: str, offset: int) -> dict[str, str]:
    """Parse POSIX.1-2001 length-prefixed PAX records without losing long paths."""

    records: dict[str, str] = {}
    cursor = 0
    while cursor < len(payload):
        separator = payload.find(b" ", cursor)
        if separator < 0:
            raise ValueError(f"invalid PAX record length in {key}@{offset}")
        try:
            length = int(payload[cursor:separator])
        except ValueError as error:
            raise ValueError(f"invalid PAX record length in {key}@{offset}") from error
        if length <= separator - cursor + 1 or cursor + length > len(payload):
            raise ValueError(f"invalid PAX record boundary in {key}@{offset}")
        record = payload[separator + 1 : cursor + length]
        if not record.endswith(b"\n") or b"=" not in record:
            raise ValueError(f"invalid PAX record body in {key}@{offset}")
        name, value = record[:-1].split(b"=", 1)
        records[name.decode("utf-8", "surrogateescape")] = value.decode(
            "utf-8", "surrogateescape"
        )
        cursor += length
    return records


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
        pax: dict[str, str] = {}
        if info.type in {tarfile.XHDTYPE, tarfile.XGLTYPE}:
            pax = _parse_pax(
                payload[512 : 512 + info.size], key=key, offset=offset + 512
            )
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
        logical_name = pax.get("path", info.name)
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


def _verify_cached_scan(item: dict) -> dict:
    client = _client()
    head = client.head_object(Bucket=BUCKET, Key=item["key"])
    identity = (
        head.get("VersionId"),
        head.get("ETag", "").strip('"'),
        int(head["ContentLength"]),
    )
    expected = (item["version_id"], item["etag"], int(item["size"]))
    if identity != expected:
        raise ValueError(f"cached archive identity is stale: {item['key']}")
    return item


def _duplicate_cache_path(directory: Path, key: str) -> Path:
    return directory / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"


def _load_duplicate_cache(
    path: Path, archive: dict, expected_names: Counter[str]
) -> list[tuple[str, str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("schema_version") != "task154-reco-style-duplicate-archive/1"
        or value.get("key") != archive["key"]
        or value.get("version_id") != archive["version_id"]
        or value.get("expected_names")
        != [[name, count] for name, count in sorted(expected_names.items())]
    ):
        raise ValueError(f"stale or invalid duplicate hash cache: {path}")
    results = [tuple(item) for item in value.get("results", [])]
    observed = Counter(item[0] for item in results if len(item) == 2)
    if observed != expected_names or any(
        len(item) != 2
        or not isinstance(item[1], str)
        or len(item[1]) != 64
        for item in results
    ):
        raise ValueError(f"duplicate hash cache census differs: {path}")
    return [(str(name), str(digest)) for name, digest in results]


def _config(client) -> tuple[dict, list[dict]]:
    head = client.head_object(Bucket=BUCKET, Key=CONFIG_KEY)
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError("Task 154 style config lacks a VersionId")
    response = client.get_object(Bucket=BUCKET, Key=CONFIG_KEY, VersionId=version_id)
    body = response["Body"]
    try:
        payload = body.read()
    finally:
        body.close()
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) != EXPECTED_CONFIG_ROWS:
        raise ValueError("Task 154 config row count differs")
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


def _hash_archive_duplicates(
    archive: dict, expected_names: Counter[str]
) -> list[tuple[str, str]]:
    """Stream one exact archive version and hash every requested duplicate member."""

    last_error: Exception | None = None
    for attempt in range(5):
        body = None
        try:
            client = _client()
            response = client.get_object(
                Bucket=BUCKET,
                Key=archive["key"],
                VersionId=archive["version_id"],
            )
            if response.get("VersionId") != archive["version_id"]:
                raise ValueError(f"archive VersionId readback differs: {archive['key']}")
            body = response["Body"]
            results: list[tuple[str, str]] = []
            observed: Counter[str] = Counter()
            with tarfile.open(fileobj=body, mode="r|*") as source:
                for info in source:
                    if not info.isfile():
                        continue
                    name = PurePosixPath(info.name).name
                    if name not in expected_names:
                        continue
                    member = source.extractfile(info)
                    if member is None:
                        raise ValueError(
                            f"could not stream duplicate member {name} "
                            f"from {archive['key']}"
                        )
                    digest = hashlib.sha256()
                    while chunk := member.read(8 * 1024 * 1024):
                        digest.update(chunk)
                    observed[name] += 1
                    results.append((name, digest.hexdigest()))
            if observed != expected_names:
                raise ValueError(
                    f"streamed duplicate-member census differs for {archive['key']}: "
                    f"expected={sum(expected_names.values())} "
                    f"observed={sum(observed.values())}"
                )
            return results
        except Exception as error:
            last_error = error
            if attempt + 1 < 5:
                time.sleep(min(2**attempt, 8))
        finally:
            if body is not None:
                body.close()
    raise RuntimeError(f"failed duplicate stream hash for {archive['key']}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PIPELINE_ROOT / "verification" / "source_inventory.json.gz",
    )
    parser.add_argument(
        "--scan-cache",
        type=Path,
        default=Path("/tmp/task154-reco-style-archive-scans-v2.json"),
    )
    parser.add_argument(
        "--duplicate-cache-dir",
        type=Path,
        default=Path("/tmp/task154-reco-style-duplicate-hashes-v1"),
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
    if args.scan_cache.exists():
        cached = json.loads(args.scan_cache.read_text(encoding="utf-8"))
        if (
            cached.get("schema_version") != "task154-reco-style-archive-scans/2"
            or cached.get("keys") != keys
        ):
            raise ValueError(f"unsupported or mismatched scan cache: {args.scan_cache}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            verified = list(pool.map(_verify_cached_scan, cached["scans"]))
        scans = {item["key"]: item for item in verified}
        if sorted(scans) != keys:
            raise ValueError("cached Task 154 archive keys differ")
        print(
            f"verified cached identities for {len(scans)} archives in "
            f"{time.time() - started:.1f}s",
            flush=True,
        )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_map = {pool.submit(_scan_archive, key): key for key in keys}
            for complete, future in enumerate(
                concurrent.futures.as_completed(future_map), 1
            ):
                item = future.result()
                scans[item["key"]] = item
                if complete % 8 == 0 or complete == len(keys):
                    print(
                        f"indexed {complete}/{len(keys)} archives in "
                        f"{time.time() - started:.1f}s",
                        flush=True,
                    )
        cache = {
            "schema_version": "task154-reco-style-archive-scans/2",
            "keys": keys,
            "scans": [scans[key] for key in keys],
        }
        args.scan_cache.parent.mkdir(parents=True, exist_ok=True)
        with args.scan_cache.open("x", encoding="utf-8") as output:
            json.dump(cache, output, ensure_ascii=False, separators=(",", ":"))
        print(f"wrote verified scan cache: {args.scan_cache}", flush=True)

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
    duplicate_by_archive: dict[str, Counter[str]] = defaultdict(Counter)
    for role, names in by_role.items():
        for name, locations in names.items():
            if len(locations) > 1:
                for location in locations:
                    duplicate_by_archive[location["key"]][name] += 1
    duplicate_roles = {
        (location["key"], name): role
        for role, names in by_role.items()
        for name, locations in names.items()
        if len(locations) > 1
        for location in locations
    }
    collected: dict[tuple[str, str], set[str]] = defaultdict(set)

    def collect(key: str, results: list[tuple[str, str]]) -> None:
        for name, digest in results:
            collected[(duplicate_roles[(key, name)], name)].add(digest)

    args.duplicate_cache_dir.mkdir(parents=True, exist_ok=True)
    pending = {}
    for key, names in duplicate_by_archive.items():
        cache_path = _duplicate_cache_path(args.duplicate_cache_dir, key)
        if cache_path.exists():
            collect(key, _load_duplicate_cache(cache_path, scans[key], names))
            print(f"verified cached duplicate hashes: {key}", flush=True)
        else:
            pending[key] = names

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(64, args.workers)) as pool:
        futures = {
            pool.submit(_hash_archive_duplicates, scans[key], names): key
            for key, names in pending.items()
        }
        for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
            key = futures[future]
            results = future.result()
            cache_path = _duplicate_cache_path(args.duplicate_cache_dir, key)
            cache_value = {
                "schema_version": "task154-reco-style-duplicate-archive/1",
                "key": key,
                "version_id": scans[key]["version_id"],
                "expected_names": [
                    [name, count] for name, count in sorted(pending[key].items())
                ],
                "results": results,
            }
            with cache_path.open("x", encoding="utf-8") as output:
                json.dump(cache_value, output, ensure_ascii=False, separators=(",", ":"))
            collect(key, results)
            print(
                f"stream-hashed {completed}/{len(futures)} uncached "
                "duplicate-bearing archives",
                flush=True,
            )
    for identity, hashes in collected.items():
        if len(hashes) != 1:
            raise ValueError(f"conflicting duplicate payloads: {identity}")
        duplicate_hashes[identity] = next(iter(hashes))

    config, rows = _config(client)
    triples = set()
    pairs = set()
    sources = set()
    targets = set()
    missing = Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"invalid Task 154 config row {index}")
        if set(row) != {"instruction_final_refine", "src_video", "tar_video"}:
            raise ValueError(f"unexpected Task 154 config fields at row {index}")
        src = row["src_video"]
        target = row["tar_video"]
        prompt = row["instruction_final_refine"]
        if not isinstance(src, str) or not isinstance(target, str):
            raise ValueError(f"non-string Task 154 media path at config row {index}")
        triple = (src, target, prompt)
        src_basename = PurePosixPath(src).name
        target_basename = PurePosixPath(target).name
        if (
            not isinstance(prompt, str)
            or prompt != prompt.strip()
            or not prompt.startswith("Convert the video into ")
            or len(prompt) > 500
            or not src.startswith("style/src_videos/")
            or not target.startswith("style/tar_videos/")
            or not src_basename.endswith(".mp4")
            or not target_basename.endswith(".mp4")
            or not target_basename.startswith(src_basename[:-4] + "-")
            or triple in triples
        ):
            raise ValueError(f"invalid Task 154 config contract at row {index}")
        triples.add(triple)
        pairs.add((src, target))
        sources.add(src)
        targets.add(target)
        if src_basename not in by_role["source"]:
            missing["source"] += 1
        if target_basename not in by_role["target"]:
            missing["target"] += 1
    if missing:
        raise ValueError(f"Task 154 config has missing media: {dict(missing)}")
    if len(pairs) != EXPECTED_UNIQUE_MEDIA_PAIRS:
        raise ValueError("Task 154 unique media-pair count differs")
    if len(sources) != EXPECTED_UNIQUE_SOURCE_MEMBERS:
        raise ValueError("Task 154 unique source count differs")
    if len(targets) != EXPECTED_UNIQUE_TARGET_MEMBERS:
        raise ValueError("Task 154 unique target count differs")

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
        "schema_version": "task154-reco-style-source-inventory/1",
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
            "unique_config_sources": len(sources),
            "unique_config_targets": len(targets),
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
