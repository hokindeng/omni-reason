#!/usr/bin/env python3
"""Enumerate Task 446 candidates directly from the source-native ZIPs.

This is generation plumbing, not a Dataset Report. It emits the exact source
identities required for deterministic generation and may use an external cache.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import http.client
import json
import struct
import sys
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import SplitResult, urlsplit

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (BUCKET, EXPECTED_ELIGIBLE_SAMPLES, EXPECTED_FAMILY_RECORDS,
    EXPECTED_SOURCE_ARCHIVES, FIRST_FAMILY_PROMPT_ORDINAL_IN_SHARD_501, FIRST_SOURCE_SHARD,
    INVENTORY_SCHEMA, LAST_SOURCE_SHARD, RAW_PREFIX, REGION, SOURCE_REVISION, TASK_ID, TASK_NAME)
from src.pipeline.inventory import canonical_json_bytes, digest
from src.pipeline.remote_zip import S3RangeReader
from src.pipeline.semantics import classify_instruction_list

SUFFIXES = {"prompt": "_prompt.txt", "input": "_src_video.mp4", "target": "_tgt_video.mp4",
            "reference": "_img_ref.jpeg", "bbox": "_img_bbox.jpeg", "circle": "_img_circle.jpeg"}
CLIENT_CONFIG = Config(read_timeout=120, max_pool_connections=64,
                       retries={"max_attempts": 8, "mode": "adaptive"})
THREAD_LOCAL = threading.local()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(value))
    temporary.replace(path)


def split_member(filename: str) -> tuple[str, str] | None:
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member: {filename}")
    for kind, suffix in SUFFIXES.items():
        if filename.endswith(suffix):
            source_id = PurePosixPath(filename[:-len(suffix)]).name
            if len(source_id) != 32 or any(c not in "0123456789abcdef" for c in source_id):
                raise ValueError(f"invalid publisher sample ID: {filename}")
            return source_id, kind
    return None


def member_record(info: zipfile.ZipInfo) -> dict[str, Any]:
    if info.file_size <= 0 or info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"invalid source member: {info.filename}")
    return {"path": info.filename, "bytes": info.file_size, "crc32": f"{info.CRC:08x}",
            "compression": info.compress_type, "header_offset": info.header_offset}


def list_archives(client: Any) -> list[dict[str, Any]]:
    current: dict[int, dict[str, Any]] = {}
    deleted: set[int] = set()
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=RAW_PREFIX):
        for marker in page.get("DeleteMarkers", []):
            relative = marker["Key"][len(RAW_PREFIX):]
            if marker.get("IsLatest") and relative.endswith(".zip") and relative[:-4].isdigit():
                deleted.add(int(relative[:-4]))
        for item in page.get("Versions", []):
            relative = item["Key"][len(RAW_PREFIX):]
            if not item.get("IsLatest") or not relative.endswith(".zip") or not relative[:-4].isdigit():
                continue
            shard = int(relative[:-4])
            if FIRST_SOURCE_SHARD <= shard <= LAST_SOURCE_SHARD:
                if shard in current:
                    raise ValueError(f"duplicate current archive for shard {shard}")
                current[shard] = {"shard": shard, "key": item["Key"], "version_id": item["VersionId"],
                                  "etag": item["ETag"].strip('"'), "bytes": int(item["Size"]),
                                  "last_modified": item["LastModified"].isoformat()}
    expected = set(range(FIRST_SOURCE_SHARD, LAST_SOURCE_SHARD + 1))
    if deleted & expected or set(current) != expected:
        raise ValueError("source archive corridor is incomplete or deleted")

    def bind(row: dict[str, Any]) -> dict[str, Any]:
        worker = boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG)
        head = worker.head_object(Bucket=BUCKET, Key=row["key"], VersionId=row["version_id"])
        source_sha = head.get("Metadata", {}).get("source-sha256")
        if int(head["ContentLength"]) != row["bytes"] or head["ETag"].strip('"') != row["etag"]:
            raise ValueError(f"archive head differs for shard {row['shard']}")
        if not isinstance(source_sha, str) or len(source_sha) != 64:
            raise ValueError(f"missing source-sha256 for shard {row['shard']}")
        return {**row, "sha256": source_sha}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        rows = list(executor.map(bind, [current[index] for index in sorted(current)]))
    if len(rows) != EXPECTED_SOURCE_ARCHIVES:
        raise ValueError("source archive count differs")
    return rows


def _connection(url: SplitResult) -> http.client.HTTPSConnection:
    connection = getattr(THREAD_LOCAL, "connection", None)
    if connection is None:
        connection = http.client.HTTPSConnection(url.netloc, timeout=30)
        THREAD_LOCAL.connection = connection
    return connection


def read_prompt(url: SplitResult, info: zipfile.ZipInfo) -> bytes:
    request_path = url.path + "?" + url.query
    start = info.header_offset
    end = start + 30 + len(info.filename.encode("utf-8")) + len(info.extra) + info.file_size + 1024 - 1
    for attempt in range(6):
        connection = _connection(url)
        try:
            connection.request("GET", request_path, headers={"Range": f"bytes={start}-{end}"})
            response = connection.getresponse()
            payload = response.read()
            header = struct.unpack("<IHHHHHIIIHH", payload[:30]) if len(payload) >= 30 else None
            if response.status == 206 and header is not None:
                signature, compression = header[0], header[3]
                name_length, extra_length = header[-2], header[-1]
                data = payload[30 + name_length + extra_length:30 + name_length + extra_length + info.file_size]
                if signature == 0x04034B50 and compression == zipfile.ZIP_STORED and len(data) == info.file_size:
                    return data
            raise ValueError(f"local ZIP header differs: {info.filename}")
        except Exception:
            try: connection.close()
            except Exception: pass
            THREAD_LOCAL.connection = None
            if attempt + 1 == 6: raise
            time.sleep(0.2 * (2 ** attempt))
    raise AssertionError("unreachable")


def scan_archive(archive: dict[str, Any], cache_dir: Path, prompt_workers: int) -> dict[str, Any]:
    checkpoint = cache_dir / f"{archive['shard']:03d}.json"
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
        if cached.get("archive") != archive:
            raise ValueError(f"stale runtime cache: {checkpoint}")
        if "family_count" not in cached and "weather_family_count" in cached:
            cached["family_count"] = cached["weather_family_count"]
        return cached
    client = boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG)
    reader = S3RangeReader(client, bucket=BUCKET, key=archive["key"],
                           version_id=archive["version_id"], size=archive["bytes"])
    with zipfile.ZipFile(reader) as handle:
        infos = handle.infolist()
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    prompts: list[zipfile.ZipInfo] = []
    for info in infos:
        if info.is_dir(): continue
        parsed = split_member(info.filename)
        if parsed is None: continue
        source_id, kind = parsed
        slot = by_sample.setdefault(source_id, {})
        if kind in slot: raise ValueError(f"duplicate {kind} for {source_id}")
        slot[kind] = member_record(info)
        if kind == "prompt": prompts.append(info)
    family = prompts[FIRST_FAMILY_PROMPT_ORDINAL_IN_SHARD_501:] if archive["shard"] == FIRST_SOURCE_SHARD else prompts
    url = urlsplit(client.generate_presigned_url("get_object", Params={"Bucket": BUCKET,
        "Key": archive["key"], "VersionId": archive["version_id"]}, ExpiresIn=3600))
    with concurrent.futures.ThreadPoolExecutor(max_workers=prompt_workers) as executor:
        payloads = list(executor.map(lambda info: read_prompt(url, info), family))
    candidates = []
    for info, payload in zip(family, payloads, strict=True):
        source_id, _ = split_member(info.filename) or (None, None)
        if source_id is None: raise AssertionError("prompt parsing changed")
        members = by_sample[source_id]
        if set(members) != {"prompt", "input", "target"}:
            raise ValueError(f"source member shape differs for {source_id}")
        prompt = json.loads(payload.decode("utf-8"))
        stem = info.filename[:-len(SUFFIXES["prompt"])]
        if prompt.get("src_video_path") != stem + SUFFIXES["input"] or prompt.get("tgt_video_path") != stem + SUFFIXES["target"]:
            raise ValueError(f"prompt media pointers differ: {info.filename}")
        instructions = prompt.get("instructions")
        eligible, _, tags = classify_instruction_list(instructions)
        if not eligible: continue
        clean = [item.strip() for item in instructions]
        candidates.append({"source_sample_id": source_id, "shard": archive["shard"],
            "archive": {key: archive[key] for key in ("key", "version_id", "etag", "bytes", "sha256")},
            "members": {kind: members[kind] for kind in ("prompt", "input", "target")},
            "instructions": clean, "selected_instruction": clean[0], "semantic_tags": list(tags)})
    result = {"archive": archive, "family_count": len(family), "candidates": candidates}
    atomic_json(checkpoint, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="External resumable cache; keep outside the repository")
    parser.add_argument("--archive-workers", type=int, default=6)
    parser.add_argument("--prompt-workers", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(f"refusing to overwrite: {args.output}")
    if not 1 <= args.archive_workers <= 12 or not 1 <= args.prompt_workers <= 32:
        raise SystemExit("worker counts outside safe bounds")
    archives = list_archives(boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.archive_workers) as executor:
        rows = list(executor.map(lambda archive: scan_archive(archive, args.cache_dir, args.prompt_workers), archives))
    rows.sort(key=lambda row: row["archive"]["shard"])
    if sum(row["family_count"] for row in rows) != EXPECTED_FAMILY_RECORDS:
        raise ValueError("source family boundary count differs")
    candidates = [candidate for row in rows for candidate in row["candidates"]]
    candidates.sort(key=lambda row: (row["shard"], row["source_sample_id"]))
    for ordinal, candidate in enumerate(candidates): candidate["ordinal"] = ordinal
    if len(candidates) != EXPECTED_ELIGIBLE_SAMPLES:
        raise ValueError(f"eligible candidate count differs: {len(candidates)}")
    identity = [{"source_sample_id": row["source_sample_id"], "shard": row["shard"],
        "archive_version_id": row["archive"]["version_id"],
        "members": {kind: {"path": row["members"][kind]["path"], "size": row["members"][kind]["bytes"],
            "crc32": row["members"][kind]["crc32"], "compression": row["members"][kind]["compression"],
            "header_offset": row["members"][kind]["header_offset"]} for kind in ("prompt", "input", "target")},
        "instructions": row["instructions"], "semantic_tags": row["semantic_tags"]} for row in candidates]
    manifest = {"schema_version": INVENTORY_SCHEMA, "task": {"id": TASK_ID, "name": TASK_NAME},
        "source": {"revision": SOURCE_REVISION, "bucket": BUCKET, "prefix": RAW_PREFIX,
                   "archive_count": len(archives), "inventory_sha256": digest(archives), "objects": archives},
        "eligible_count": len(candidates), "candidate_identity_sha256": digest(identity), "candidates": candidates}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(canonical_json_bytes(manifest))
    print(f"PASS eligible={len(candidates)} identity={manifest['candidate_identity_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
