#!/usr/bin/env python3
"""Build the exact-version, complete-prompt Task 445 source inventory."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import http.client
import json
import os
import struct
import sys
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import SplitResult, urlsplit

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET,
    EXPECTED_SOURCE_ARCHIVES,
    EXPECTED_WEATHER_FAMILY_RECORDS,
    FIRST_SOURCE_SHARD,
    FIRST_WEATHER_PROMPT_ORDINAL_IN_SHARD_501,
    INVENTORY_SCHEMA,
    LAST_SOURCE_SHARD,
    RAW_PREFIX,
    REGION,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.inventory import canonical_json_bytes, digest  # noqa: E402
from src.pipeline.remote_zip import S3RangeReader  # noqa: E402
from src.pipeline.semantics import classify_instruction_list  # noqa: E402


SOURCE_ID_LENGTH = 32
SUFFIXES = {
    "prompt": "_prompt.txt",
    "input": "_src_video.mp4",
    "target": "_tgt_video.mp4",
    "reference": "_img_ref.jpeg",
    "bbox": "_img_bbox.jpeg",
    "circle": "_img_circle.jpeg",
}
CLIENT_CONFIG = Config(
    read_timeout=120,
    max_pool_connections=64,
    retries={"max_attempts": 8, "mode": "adaptive"},
)
THREAD_LOCAL = threading.local()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(value))
    temporary.replace(path)


def atomic_json_gz(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(canonical_json_bytes(value))
    temporary.replace(path)


def split_member(filename: str) -> tuple[str, str] | None:
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member: {filename}")
    for kind, suffix in SUFFIXES.items():
        if filename.endswith(suffix):
            source_id = PurePosixPath(filename[: -len(suffix)]).name
            if len(source_id) != SOURCE_ID_LENGTH or any(c not in "0123456789abcdef" for c in source_id):
                raise ValueError(f"invalid publisher sample ID: {filename}")
            return source_id, kind
    return None


def member_record(info: zipfile.ZipInfo) -> dict[str, Any]:
    if info.file_size <= 0:
        raise ValueError(f"empty ZIP member: {info.filename}")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Task 445 requires ZIP_STORED source members: {info.filename}")
    return {
        "path": info.filename,
        "bytes": info.file_size,
        "crc32": f"{info.CRC:08x}",
        "compression": info.compress_type,
        "header_offset": info.header_offset,
    }


def list_current_archives(client: Any) -> list[dict[str, Any]]:
    current: dict[int, dict[str, Any]] = {}
    deleted: set[int] = set()
    paginator = client.get_paginator("list_object_versions")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=RAW_PREFIX):
        for marker in page.get("DeleteMarkers", []):
            relative = marker["Key"][len(RAW_PREFIX) :]
            if marker.get("IsLatest") and relative.endswith(".zip") and relative[:-4].isdigit():
                deleted.add(int(relative[:-4]))
        for item in page.get("Versions", []):
            key = item["Key"]
            if not key.startswith(RAW_PREFIX) or not item.get("IsLatest"):
                continue
            relative = key[len(RAW_PREFIX) :]
            if not relative.endswith(".zip") or not relative[:-4].isdigit():
                continue
            shard = int(relative[:-4])
            if FIRST_SOURCE_SHARD <= shard <= LAST_SOURCE_SHARD:
                if shard in current:
                    raise ValueError(f"duplicate current version for shard {shard}")
                current[shard] = {
                    "shard": shard,
                    "key": key,
                    "version_id": item["VersionId"],
                    "etag": item["ETag"].strip('"'),
                    "bytes": int(item["Size"]),
                    "last_modified": item["LastModified"].isoformat(),
                }
    expected = set(range(FIRST_SOURCE_SHARD, LAST_SOURCE_SHARD + 1))
    if deleted & expected:
        raise ValueError(f"latest delete markers in source corridor: {sorted(deleted & expected)}")
    if set(current) != expected:
        raise ValueError(f"source corridor mismatch; missing={sorted(expected - set(current))}")

    def bind_metadata(row: dict[str, Any]) -> dict[str, Any]:
        worker = boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG)
        head = worker.head_object(Bucket=BUCKET, Key=row["key"], VersionId=row["version_id"])
        if int(head["ContentLength"]) != row["bytes"] or head["ETag"].strip('"') != row["etag"]:
            raise ValueError(f"head identity differs for shard {row['shard']}")
        source_sha256 = head.get("Metadata", {}).get("source-sha256")
        if not isinstance(source_sha256, str) or len(source_sha256) != 64:
            raise ValueError(f"missing source-sha256 metadata for shard {row['shard']}")
        return {**row, "sha256": source_sha256}

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        rows = list(executor.map(bind_metadata, [current[index] for index in sorted(current)]))
    if len(rows) != EXPECTED_SOURCE_ARCHIVES:
        raise AssertionError("source archive count invariant failed")
    return rows


def _connection(url: SplitResult) -> http.client.HTTPSConnection:
    connection = getattr(THREAD_LOCAL, "connection", None)
    if connection is None:
        connection = http.client.HTTPSConnection(url.netloc, timeout=30)
        THREAD_LOCAL.connection = connection
    return connection


def read_stored_prompt(url: SplitResult, info: zipfile.ZipInfo) -> bytes:
    path = url.path + "?" + url.query
    start = info.header_offset
    end = start + 30 + len(info.filename.encode("utf-8")) + len(info.extra) + 1024 + info.file_size - 1
    for attempt in range(6):
        connection = _connection(url)
        try:
            connection.request("GET", path, headers={"Range": f"bytes={start}-{end}"})
            response = connection.getresponse()
            payload = response.read()
            if response.status == 206 and len(payload) >= 30:
                header = struct.unpack("<IHHHHHIIIHH", payload[:30])
                signature, flags, compression = header[0], header[2], header[3]
                name_length, extra_length = header[-2], header[-1]
                data = payload[30 + name_length + extra_length : 30 + name_length + extra_length + info.file_size]
                if signature == 0x04034B50 and compression == zipfile.ZIP_STORED and len(data) == info.file_size:
                    return data
                raise ValueError(f"local ZIP header differs: {info.filename}; flags={flags}")
        except Exception:
            try:
                connection.close()
            except Exception:
                pass
            THREAD_LOCAL.connection = None
            if attempt + 1 == 6:
                raise
            time.sleep(0.2 * (2**attempt))
    raise AssertionError("unreachable")


def scan_archive(archive: dict[str, Any], checkpoint_dir: Path, prompt_workers: int) -> dict[str, Any]:
    checkpoint = checkpoint_dir / f"{archive['shard']:03d}.json"
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
        if cached.get("archive") != archive:
            raise ValueError(f"stale checkpoint identity: {checkpoint}")
        return cached
    client = boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG)
    reader = S3RangeReader(
        client,
        bucket=BUCKET,
        key=archive["key"],
        version_id=archive["version_id"],
        size=archive["bytes"],
    )
    with zipfile.ZipFile(reader) as handle:
        infos = handle.infolist()
    by_sample: dict[str, dict[str, dict[str, Any]]] = {}
    prompt_infos: list[zipfile.ZipInfo] = []
    unknown = 0
    for info in infos:
        if info.is_dir():
            continue
        parsed = split_member(info.filename)
        if parsed is None:
            unknown += 1
            continue
        source_id, kind = parsed
        slot = by_sample.setdefault(source_id, {})
        if kind in slot:
            raise ValueError(f"duplicate {kind} member for {source_id}")
        slot[kind] = member_record(info)
        if kind == "prompt":
            prompt_infos.append(info)
    family_prompts = (
        prompt_infos[FIRST_WEATHER_PROMPT_ORDINAL_IN_SHARD_501:]
        if archive["shard"] == FIRST_SOURCE_SHARD
        else prompt_infos
    )
    url = urlsplit(
        client.generate_presigned_url(
            "get_object",
            Params={"Bucket": BUCKET, "Key": archive["key"], "VersionId": archive["version_id"]},
            ExpiresIn=3600,
        )
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=prompt_workers) as executor:
        prompt_payloads = list(executor.map(lambda info: read_stored_prompt(url, info), family_prompts))
    candidates = []
    exclusions = Counter()
    instruction_lengths = Counter()
    for prompt_info, payload in zip(family_prompts, prompt_payloads, strict=True):
        source_id, _ = split_member(prompt_info.filename) or (None, None)
        if source_id is None:
            raise AssertionError("prompt member parsing changed")
        members = by_sample[source_id]
        if set(members) != {"prompt", "input", "target"}:
            raise ValueError(f"weather-family member shape differs for {source_id}: {sorted(members)}")
        try:
            prompt = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid prompt JSON: {prompt_info.filename}") from exc
        stem = prompt_info.filename[: -len(SUFFIXES["prompt"])]
        expected_paths = {
            "src_video_path": stem + SUFFIXES["input"],
            "tgt_video_path": stem + SUFFIXES["target"],
            "img_ref_path": None,
            "img_bbox_path": None,
            "img_circle_path": None,
        }
        for field, expected in expected_paths.items():
            if prompt.get(field) != expected:
                raise ValueError(f"{prompt_info.filename}: {field} differs")
        instructions = prompt.get("instructions")
        instruction_lengths[len(instructions) if isinstance(instructions, list) else -1] += 1
        eligible, reason, tags = classify_instruction_list(instructions)
        if not eligible:
            exclusions[reason] += 1
            continue
        clean = [item.strip() for item in instructions]
        candidates.append(
            {
                "source_sample_id": source_id,
                "shard": archive["shard"],
                "archive": {key: archive[key] for key in ("key", "version_id", "etag", "bytes", "sha256")},
                "members": {kind: members[kind] for kind in ("prompt", "input", "target")},
                "instructions": clean,
                "selected_instruction": clean[0],
                "semantic_tags": list(tags),
            }
        )
    result = {
        "archive": archive,
        "member_count": len(infos),
        "prompt_count": len(prompt_infos),
        "weather_family_count": len(family_prompts),
        "eligible_count": len(candidates),
        "exclusions": dict(sorted(exclusions.items())),
        "instruction_lengths": {str(key): value for key, value in sorted(instruction_lengths.items())},
        "unknown_members": unknown,
        "candidates": candidates,
    }
    atomic_json(checkpoint, result)
    return result


def nearest_rank(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, int(len(ordered) * fraction + 0.999999) - 1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--archive-workers", type=int, default=6)
    parser.add_argument("--prompt-workers", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.archive_workers <= 12 or not 1 <= args.prompt_workers <= 32:
        raise SystemExit("worker counts outside safe bounds")
    client = boto3.client("s3", region_name=REGION, config=CLIENT_CONFIG)
    archives = list_current_archives(client)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.archive_workers) as executor:
        futures = {
            executor.submit(scan_archive, archive, args.checkpoint_dir, args.prompt_workers): archive
            for archive in archives
        }
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                f"shard={row['archive']['shard']} family={row['weather_family_count']} eligible={row['eligible_count']}",
                flush=True,
            )
    rows.sort(key=lambda row: row["archive"]["shard"])
    weather_family_count = sum(row["weather_family_count"] for row in rows)
    if weather_family_count != EXPECTED_WEATHER_FAMILY_RECORDS:
        raise ValueError(f"weather-family count differs: {weather_family_count}")
    candidates = [candidate for row in rows for candidate in row.pop("candidates")]
    candidates.sort(key=lambda row: (row["shard"], row["source_sample_id"]))
    for ordinal, candidate in enumerate(candidates):
        candidate["ordinal"] = ordinal
    identity = [
        {
            "source_sample_id": row["source_sample_id"],
            "shard": row["shard"],
            "archive_version_id": row["archive"]["version_id"],
            "members": {
                kind: {
                    "path": row["members"][kind]["path"],
                    "size": row["members"][kind]["bytes"],
                    "crc32": row["members"][kind]["crc32"],
                    "compression": row["members"][kind]["compression"],
                    "header_offset": row["members"][kind]["header_offset"],
                }
                for kind in ("prompt", "input", "target")
            },
            "instructions": row["instructions"],
            "semantic_tags": row["semantic_tags"],
        }
        for row in candidates
    ]
    exclusions = Counter()
    instruction_lengths = Counter()
    for row in rows:
        exclusions.update(row["exclusions"])
        instruction_lengths.update({int(key): value for key, value in row["instruction_lengths"].items()})
    tag_counts = Counter(tag for row in candidates for tag in row["semantic_tags"])
    payload_sizes = [
        row["members"]["input"]["bytes"] + row["members"]["target"]["bytes"]
        for row in candidates
    ]
    source_signatures = Counter(
        (row["members"]["input"]["bytes"], row["members"]["input"]["crc32"])
        for row in candidates
    )
    manifest = {
        "schema_version": INVENTORY_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source": {
            "dataset": "RefVideo6M/RefVideo6M",
            "revision": SOURCE_REVISION,
            "bucket": BUCKET,
            "prefix": RAW_PREFIX,
            "archive_count": len(archives),
            "archive_bytes": sum(row["bytes"] for row in archives),
            "inventory_sha256": digest(archives),
            "objects": archives,
        },
        "policy": {
            "family_boundary": "501.zip prompt ordinal 799 through 561.zip inclusive",
            "instruction_selection": "first exact publisher instruction",
            "season_exclusion": "exclude primary spring/summer/autumn/fall/winter palette/environment requests; retain season-adjacent rows only when the primary effect is weather/time-of-day",
            "order": "numeric shard then lowercase publisher sample ID",
            "split": "publisher-unsplit",
        },
        "weather_family_count": weather_family_count,
        "eligible_count": len(candidates),
        "exclusions": dict(sorted(exclusions.items())),
        "instruction_lengths": {str(key): value for key, value in sorted(instruction_lengths.items())},
        "semantic_tag_counts": dict(sorted(tag_counts.items())),
        "source_signature_groups": len(source_signatures),
        "repeated_source_signature_groups": sum(count > 1 for count in source_signatures.values()),
        "candidate_payload_bytes": {
            "minimum": min(payload_sizes),
            "median": nearest_rank(payload_sizes, 0.50),
            "p95": nearest_rank(payload_sizes, 0.95),
            "p99": nearest_rank(payload_sizes, 0.99),
            "maximum": max(payload_sizes),
        },
        "candidate_identity_sha256": digest(identity),
        "archives": rows,
        "candidates": candidates,
    }
    if args.output.exists():
        existing = args.output.read_bytes()
        temporary = args.output.with_suffix(args.output.suffix + ".rebuild")
        atomic_json_gz(temporary, manifest)
        rebuilt = temporary.read_bytes()
        temporary.unlink()
        if rebuilt != existing:
            raise FileExistsError("refusing to overwrite a different source inventory")
        print(f"PASS unchanged eligible={len(candidates)} digest={manifest['candidate_identity_sha256']}")
        return 0
    atomic_json_gz(args.output, manifest)
    print(f"PASS eligible={len(candidates)} digest={manifest['candidate_identity_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
