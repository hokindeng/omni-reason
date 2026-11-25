#!/usr/bin/env python3
"""Create-only ingest of pinned How2Sign side-view sentence shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


REPOSITORY = "aipieces/How2Sign"
REVISION = "1231830fc1e8d77555a245ca22353b144e168111"
BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/Task_584_frontal_asl_to_temporally_aligned_side_view_"
    "data-pipeline/How2Sign/side-clips/" + REVISION + "/"
)
FRONT_PREFIX = (
    "raw/taxonomy/Task_8_sign_language_recognition_subtitling/"
    "How2Sign/sentence_level/"
)
OWNER = "task-owner"
TASK = "Task_584"
SPLITS = ("train", "val", "test")


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def api_json(url: str) -> object:
    request = urllib.request.Request(url, headers={"User-Agent": "task584-raw-ingest/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def discover_shards() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in SPLITS:
        directory = f"{split}_rgb_side_clips"
        url = (
            f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/"
            f"{REVISION}/{directory}?recursive=true&expand=false&limit=1000"
        )
        for item in api_json(url):
            if item.get("type") != "file" or not str(item.get("path", "")).endswith(".zip"):
                continue
            rows.append(
                {
                    "split": split,
                    "path": str(item["path"]),
                    "size": int(item["size"]),
                    "git_oid": str(item["oid"]),
                }
            )
    rows.sort(key=lambda row: (SPLITS.index(str(row["split"])), str(row["path"])))
    if [sum(row["split"] == split for row in rows) for split in SPLITS] != [32, 18, 12]:
        raise RuntimeError("unexpected pinned mirror shard census")
    return rows


def normalized_id(filename: str, view: str) -> str:
    suffix = f"-rgb_{view}.mp4"
    if not filename.endswith(suffix):
        raise ValueError(f"unexpected {view} filename: {filename}")
    return filename[: -len(suffix)]


def head_or_none(s3, key: str) -> dict[str, object] | None:
    try:
        return s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def ingest_shard(row: dict[str, object], root: Path) -> dict[str, object]:
    split = str(row["split"])
    source_path = str(row["path"])
    filename = Path(source_path).name
    local_path = root / split / filename
    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
        f"{urllib.parse.quote(source_path, safe='/')}?download=true"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "task584-raw-ingest/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response, local_path.open("wb") as output:
        shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
    observed_size = local_path.stat().st_size
    if observed_size != int(row["size"]):
        raise RuntimeError(f"size mismatch for {source_path}: {observed_size} != {row['size']}")
    digest = sha256_file(local_path)

    members: list[dict[str, object]] = []
    with zipfile.ZipFile(local_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            basename = Path(info.filename).name
            clip_id = normalized_id(basename, "side")
            members.append(
                {
                    "clip_id": clip_id,
                    "filename": basename,
                    "member": info.filename,
                    "size": info.file_size,
                    "compressed_size": info.compress_size,
                    "crc32": f"{info.CRC:08x}",
                }
            )
        bad_member = archive.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP CRC failure in {source_path}: {bad_member}")
    members.sort(key=lambda item: str(item["clip_id"]))

    key = RAW_PREFIX + split + "/" + filename
    s3 = boto3.client("s3", region_name="us-east-2")
    existing = head_or_none(s3, key)
    if existing is not None:
        metadata = existing.get("Metadata", {})
        if int(existing["ContentLength"]) != observed_size or metadata.get("sha256") != digest:
            raise RuntimeError(f"refusing to overwrite non-identical s3://{BUCKET}/{key}")
    else:
        s3.upload_file(
            str(local_path),
            BUCKET,
            key,
            ExtraArgs={
                "Tagging": urllib.parse.urlencode({"Owner": OWNER, "Task": TASK}),
                "Metadata": {
                    "sha256": digest,
                    "source-revision": REVISION,
                    "source-git-oid": str(row["git_oid"]),
                },
                "ContentType": "application/zip",
            },
        )
    head = s3.head_object(Bucket=BUCKET, Key=key)
    tags = {
        item["Key"]: item["Value"]
        for item in s3.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=head["VersionId"])["TagSet"]
    }
    if tags.get("Owner") != OWNER or tags.get("Task") != TASK:
        raise RuntimeError(f"required object tags missing on s3://{BUCKET}/{key}")
    local_path.unlink()
    return {
        **row,
        "sha256": digest,
        "s3_uri": f"s3://{BUCKET}/{key}",
        "version_id": head["VersionId"],
        "etag": str(head["ETag"]).strip('"'),
        "member_count": len(members),
        "members": members,
    }


def front_inventory(s3) -> dict[str, dict[str, str]]:
    result = {split: {} for split in SPLITS}
    paginator = s3.get_paginator("list_objects_v2")
    for split in SPLITS:
        prefix = FRONT_PREFIX + split + "/raw_videos/"
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            for item in page.get("Contents", []):
                filename = Path(item["Key"]).name
                if not filename.endswith("-rgb_front.mp4"):
                    continue
                result[split][normalized_id(filename, "front")] = f"s3://{BUCKET}/{item['Key']}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/opt/task584/raw-side"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("/opt/task584/raw-manifest.json"))
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("--workers must be in [1, 16]")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    shards = discover_shards()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(ingest_shard, row, args.work_dir) for row in shards]
        ingested = [future.result() for future in futures]
    ingested.sort(key=lambda row: (SPLITS.index(str(row["split"])), str(row["path"])))

    s3 = boto3.client("s3", region_name="us-east-2")
    fronts = front_inventory(s3)
    split_summary: dict[str, object] = {}
    for split in SPLITS:
        side_ids = {
            str(member["clip_id"])
            for shard in ingested
            if shard["split"] == split
            for member in shard["members"]
        }
        front_ids = set(fronts[split])
        split_summary[split] = {
            "front_count": len(front_ids),
            "side_count": len(side_ids),
            "paired_count": len(front_ids & side_ids),
            "front_only": sorted(front_ids - side_ids),
            "side_only": sorted(side_ids - front_ids),
        }

    manifest = {
        "schema_version": "task584-how2sign-raw-manifest/1",
        "task_id": TASK,
        "source_dataset": "How2Sign",
        "official_source": "https://how2sign.github.io/",
        "license": "CC-BY-NC-4.0",
        "mirror_repository": REPOSITORY,
        "mirror_revision": REVISION,
        "front_raw_prefix": f"s3://{BUCKET}/{FRONT_PREFIX}",
        "side_raw_prefix": f"s3://{BUCKET}/{RAW_PREFIX}",
        "split_summary": split_summary,
        "shards": ingested,
    }
    body = canonical_json(manifest)
    manifest_sha256 = hashlib.sha256(body).hexdigest()
    manifest["manifest_sha256"] = manifest_sha256
    body = canonical_json(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(body)
    manifest_key = RAW_PREFIX + "raw-manifest.json"
    try:
        s3.put_object(
            Bucket=BUCKET,
            Key=manifest_key,
            Body=body,
            ContentType="application/json",
            Tagging=urllib.parse.urlencode({"Owner": OWNER, "Task": TASK}),
            Metadata={"sha256": hashlib.sha256(body).hexdigest()},
            IfNoneMatch="*",
        )
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
            raise
        existing = s3.get_object(Bucket=BUCKET, Key=manifest_key)["Body"].read()
        if existing != body:
            raise RuntimeError("refusing to overwrite a different Raw manifest") from exc
    print(json.dumps({
        "status": "PASS",
        "manifest": str(args.output),
        "manifest_s3_uri": f"s3://{BUCKET}/{manifest_key}",
        "manifest_sha256": hashlib.sha256(body).hexdigest(),
        "shard_count": len(ingested),
        "shard_bytes": sum(int(row["size"]) for row in ingested),
        "split_summary": split_summary,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
