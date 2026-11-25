#!/usr/bin/env python3
"""Create-only ingest of the exact continuous videos selected for Gate B."""

from __future__ import annotations

import argparse
import binascii
import hashlib
import http.client
import io
import json
import os
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig

from index_pinned_mirror import HttpRangeReader, REPOSITORY, REVISION, USER_AGENT


BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/Task_586_how2sign_asl_sentence_prefix_reconstruction_"
    f"data-pipeline/How2Sign/front-videos/{REVISION}/"
)
OWNER = "task-owner"
TASK = "Task_586"
CHUNK_SIZE = 16 * 1024 * 1024
UPLOAD_CONFIG = TransferConfig(
    multipart_threshold=8 * 1024 * 1024,
    multipart_chunksize=16 * 1024 * 1024,
    max_concurrency=8,
    use_threads=True,
)


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crc32_file(path: Path) -> str:
    checksum = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            checksum = binascii.crc32(chunk, checksum)
    return f"{checksum & 0xFFFFFFFF:08x}"


def archive_url(path: str) -> str:
    return (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
        f"{urllib.parse.quote(path, safe='/')}?download=true"
    )


def fetch_range(url: str, start: int, end: int) -> bytes:
    length = end - start + 1
    for attempt in range(6):
        request = urllib.request.Request(
            url,
            headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT},
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                if response.status != 206:
                    raise RuntimeError(f"server ignored byte Range: {response.status}")
                data = response.read(length + 1)
            if len(data) != length:
                raise http.client.IncompleteRead(data, length - len(data))
            return data
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            TimeoutError,
            urllib.error.URLError,
        ):
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def locate_member(candidate: dict[str, Any]) -> tuple[str, int]:
    url = archive_url(str(candidate["source_archive_path"]))
    reader = HttpRangeReader(url, int(candidate["source_archive_size"]))
    with zipfile.ZipFile(io.BufferedReader(reader)) as archive:
        info = archive.getinfo(str(candidate["source_member"]))
        if info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError("selected MP4 member is unexpectedly compressed")
        if info.file_size != int(candidate["source_member_size"]):
            raise RuntimeError("selected member size disagrees with mirror index")
        if f"{info.CRC:08x}" != str(candidate["source_member_crc32"]):
            raise RuntimeError("selected member CRC disagrees with mirror index")
        header_offset = info.header_offset
    local_header = fetch_range(url, header_offset, header_offset + 29)
    fields = struct.unpack("<4s5H3L2H", local_header)
    if fields[0] != b"PK\x03\x04" or fields[3] != zipfile.ZIP_STORED:
        raise RuntimeError("invalid selected member local ZIP header")
    data_offset = header_offset + 30 + fields[9] + fields[10]
    return url, data_offset


def download_member(candidate: dict[str, Any], work_dir: Path) -> Path:
    split = str(candidate["split"])
    video_id = str(candidate["video_id"])
    output = work_dir / split / f"{video_id}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(candidate["source_member_size"])
    expected_crc = str(candidate["source_member_crc32"])
    if output.is_file() and output.stat().st_size == expected_size:
        if crc32_file(output) == expected_crc:
            return output
        raise RuntimeError(f"cached source CRC mismatch: {output}")
    temporary = output.with_suffix(".mp4.partial")
    temporary.unlink(missing_ok=True)
    url, data_offset = locate_member(candidate)
    with temporary.open("wb") as handle:
        written = 0
        while written < expected_size:
            length = min(CHUNK_SIZE, expected_size - written)
            handle.write(
                fetch_range(
                    url,
                    data_offset + written,
                    data_offset + written + length - 1,
                )
            )
            written += length
    if temporary.stat().st_size != expected_size or crc32_file(temporary) != expected_crc:
        raise RuntimeError("downloaded selected source failed size/CRC validation")
    os.rename(temporary, output)
    return output


def head_or_none(s3, key: str) -> dict[str, Any] | None:
    try:
        return s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NotFound", "NoSuchKey"}:
            return None
        raise


def require_tags(s3, key: str, version_id: str) -> None:
    response = s3.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)
    tags = {item["Key"]: item["Value"] for item in response["TagSet"]}
    if tags.get("Owner") != OWNER or tags.get("Task") != TASK:
        raise RuntimeError(f"required object tags missing on s3://{BUCKET}/{key}")


def put_json_create_only(s3, key: str, value: object) -> None:
    body = canonical_json(value)
    digest = hashlib.sha256(body).hexdigest()
    try:
        response = s3.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=body,
            ContentType="application/json",
            Tagging=urllib.parse.urlencode({"Owner": OWNER, "Task": TASK}),
            Metadata={"sha256": digest},
            IfNoneMatch="*",
        )
        version_id = str(response["VersionId"])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"412", "PreconditionFailed"}:
            raise
        existing = s3.get_object(Bucket=BUCKET, Key=key)
        if existing["Body"].read() != body:
            raise RuntimeError(f"refusing to overwrite s3://{BUCKET}/{key}") from exc
        version_id = str(existing["VersionId"])
    require_tags(s3, key, version_id)


def ingest_source(s3, candidate: dict[str, Any], path: Path) -> dict[str, Any]:
    digest = sha256_file(path)
    key = RAW_PREFIX + f"selected-sources/{candidate['split']}/{candidate['video_id']}.mp4"
    metadata = {
        "sha256": digest,
        "source-revision": REVISION,
        "source-git-oid": str(candidate["source_archive_git_oid"]),
        "source-member-crc32": str(candidate["source_member_crc32"]),
    }
    head = head_or_none(s3, key)
    if head is None:
        s3.upload_file(
            str(path),
            BUCKET,
            key,
            ExtraArgs={
                "ContentType": "video/mp4",
                "Tagging": urllib.parse.urlencode({"Owner": OWNER, "Task": TASK}),
                "Metadata": metadata,
            },
            Config=UPLOAD_CONFIG,
        )
        head = s3.head_object(Bucket=BUCKET, Key=key)
    if int(head["ContentLength"]) != path.stat().st_size or head.get("Metadata") != metadata:
        raise RuntimeError(f"refusing conflicting Raw source: s3://{BUCKET}/{key}")
    version_id = str(head["VersionId"])
    require_tags(s3, key, version_id)
    record = {
        "index": int(candidate["index"]),
        "split": str(candidate["split"]),
        "video_id": str(candidate["video_id"]),
        "s3_key": key,
        "s3_uri": f"s3://{BUCKET}/{key}",
        "version_id": version_id,
        "size": path.stat().st_size,
        "sha256": digest,
        "upstream_archive_path": str(candidate["source_archive_path"]),
        "upstream_archive_size": int(candidate["source_archive_size"]),
        "upstream_archive_git_oid": str(candidate["source_archive_git_oid"]),
        "upstream_member": str(candidate["source_member"]),
        "upstream_member_size": int(candidate["source_member_size"]),
        "upstream_member_crc32": str(candidate["source_member_crc32"]),
    }
    receipt_key = RAW_PREFIX + (
        f"selected-source-receipts/{candidate['split']}/{candidate['video_id']}.json"
    )
    put_json_create_only(s3, receipt_key, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory_bytes = args.candidate_inventory.read_bytes()
    selection_bytes = args.selection_manifest.read_bytes()
    inventory = json.loads(inventory_bytes)
    selection = json.loads(selection_bytes)
    inventory_sha = hashlib.sha256(inventory_bytes).hexdigest()
    if selection["candidate_inventory_sha256"] != inventory_sha:
        raise ValueError("selection does not bind the candidate inventory")
    by_index = {int(row["index"]): row for row in inventory["candidates"]}
    candidates = [by_index[int(row["index"])] for row in selection["selections"]]
    s3 = boto3.client("s3", region_name="us-east-2")
    records = []
    for candidate in candidates:
        source_path = download_member(candidate, args.work_dir)
        records.append(ingest_source(s3, candidate, source_path))
        print(json.dumps({"ingested": candidate["video_id"]}), flush=True)
    payload = {
        "schema_version": "task586-selected-source-manifest/1",
        "task_id": TASK,
        "mirror_repository": REPOSITORY,
        "mirror_revision": REVISION,
        "candidate_inventory_sha256": inventory_sha,
        "selection_manifest_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "source_count": len(records),
        "sources": records,
    }
    payload["manifest_content_sha256"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json(payload))
    print(json.dumps({"status": "PASS", "source_count": len(records)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
