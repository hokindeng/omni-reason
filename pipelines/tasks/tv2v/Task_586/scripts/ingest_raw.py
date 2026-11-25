#!/usr/bin/env python3
"""Create-only ingest of pinned How2Sign continuous frontal-video shards."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_download


REPOSITORY = "aipieces/How2Sign"
REVISION = "1231830fc1e8d77555a245ca22353b144e168111"
BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/Task_586_how2sign_asl_sentence_prefix_reconstruction_"
    "data-pipeline/How2Sign/front-videos/" + REVISION + "/"
)
ANNOTATION_PREFIX = (
    "raw/taxonomy/Task_8_sign_language_recognition_subtitling/How2Sign/text/"
)
ANNOTATION_KEYS = {
    "train": ANNOTATION_PREFIX + "csv_1dUHSoefk9OxKJnHrHPX--I4tpm9QD0ok",
    "val": ANNOTATION_PREFIX + "csv_1Vpag7VPfdTCCJSao8Pz14rlPfekRMggI",
    "test": ANNOTATION_PREFIX + "csv_1AgwBZW26kFHS4CWNMQTCMPGkBPkH3qCu",
}
DIRECTORIES = {
    "train": "train_raw_videos",
    "val": "val_raw_videos",
    "test": "test_raw_videos",
}
EXPECTED_SHARDS = {"train": 83, "val": 14, "test": 8}
SPLITS = tuple(DIRECTORIES)
OWNER = "task-owner"
TASK = "Task_586"


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def api_json(url: str) -> object:
    request = urllib.request.Request(
        url, headers={"User-Agent": "task586-raw-ingest/1.0"}
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            json.JSONDecodeError,
            TimeoutError,
            urllib.error.URLError,
        ):
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def discover_shards() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split, directory in DIRECTORIES.items():
        url = (
            f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/"
            f"{REVISION}/{directory}?recursive=true&expand=false&limit=1000"
        )
        for item in api_json(url):
            path = str(item.get("path", ""))
            if item.get("type") != "file" or not path.endswith(".zip"):
                continue
            rows.append(
                {
                    "split": split,
                    "path": path,
                    "size": int(item["size"]),
                    "git_oid": str(item["oid"]),
                }
            )
    rows.sort(key=lambda row: (SPLITS.index(str(row["split"])), str(row["path"])))
    observed = {
        split: sum(row["split"] == split for row in rows) for split in SPLITS
    }
    if observed != EXPECTED_SHARDS:
        raise RuntimeError(f"unexpected pinned mirror shard census: {observed}")
    return rows


def head_or_none(s3, key: str) -> dict[str, object] | None:
    try:
        return s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in {
            "404",
            "NoSuchKey",
            "NotFound",
        }:
            return None
        raise


def get_tags(s3, key: str, version_id: str) -> dict[str, str]:
    response = s3.get_object_tagging(
        Bucket=BUCKET, Key=key, VersionId=version_id
    )
    return {item["Key"]: item["Value"] for item in response["TagSet"]}


def require_tags(s3, key: str, version_id: str) -> None:
    tags = get_tags(s3, key, version_id)
    if tags.get("Owner") != OWNER or tags.get("Task") != TASK:
        raise RuntimeError(f"required object tags missing on s3://{BUCKET}/{key}")


def put_json_create_only(s3, key: str, value: object) -> dict[str, object]:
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
        if exc.response.get("Error", {}).get("Code") not in {
            "PreconditionFailed",
            "412",
        }:
            raise
        existing = s3.get_object(Bucket=BUCKET, Key=key)
        if existing["Body"].read() != body:
            raise RuntimeError(f"refusing to overwrite s3://{BUCKET}/{key}") from exc
        version_id = str(existing["VersionId"])
    require_tags(s3, key, version_id)
    return {"sha256": digest, "version_id": version_id}


def normalized_video_id(filename: str) -> str:
    suffix = "-rgb_front.mp4"
    if not filename.endswith(suffix):
        raise ValueError(f"unexpected frontal-video filename: {filename}")
    return filename[: -len(".mp4")]


def download_shard(source_path: str, root: Path) -> Path:
    """Use the pinned Xet-aware client for resumable, chunk-parallel downloads."""
    downloaded = hf_hub_download(
        repo_id=REPOSITORY,
        repo_type="dataset",
        filename=source_path,
        revision=REVISION,
        local_dir=root / "huggingface",
    )
    return Path(downloaded)


def receipt_key(split: str, filename: str) -> str:
    return RAW_PREFIX + f"receipts/{split}/{filename}.json"


def load_complete_receipt(s3, row: dict[str, object]) -> dict[str, object] | None:
    key = receipt_key(str(row["split"]), Path(str(row["path"])).name)
    head = head_or_none(s3, key)
    if head is None:
        return None
    response = s3.get_object(Bucket=BUCKET, Key=key, VersionId=head["VersionId"])
    receipt = json.loads(response["Body"].read())
    for field in ("split", "path", "size", "git_oid"):
        if receipt.get(field) != row[field]:
            raise RuntimeError(f"stale or conflicting receipt: s3://{BUCKET}/{key}")
    archive_head = s3.head_object(
        Bucket=BUCKET,
        Key=str(receipt["s3_key"]),
        VersionId=str(receipt["version_id"]),
    )
    if (
        int(archive_head["ContentLength"]) != int(row["size"])
        or archive_head.get("Metadata", {}).get("sha256") != receipt["sha256"]
    ):
        raise RuntimeError(f"archive disagrees with receipt: s3://{BUCKET}/{key}")
    require_tags(s3, str(receipt["s3_key"]), str(receipt["version_id"]))
    require_tags(s3, key, str(head["VersionId"]))
    return receipt


def ingest_shard(row: dict[str, object], root: Path) -> dict[str, object]:
    s3 = boto3.client("s3", region_name="us-east-2")
    prior = load_complete_receipt(s3, row)
    if prior is not None:
        return prior

    split = str(row["split"])
    source_path = str(row["path"])
    filename = Path(source_path).name
    local_path = download_shard(source_path, root)
    if local_path.stat().st_size != int(row["size"]):
        raise RuntimeError(f"size mismatch for {source_path}")
    digest = sha256_file(local_path)

    members: list[dict[str, object]] = []
    with zipfile.ZipFile(local_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            basename = Path(info.filename).name
            members.append(
                {
                    "video_id": normalized_video_id(basename),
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
    members.sort(key=lambda item: str(item["video_id"]))

    key = RAW_PREFIX + f"archives/{split}/{filename}"
    existing = head_or_none(s3, key)
    if existing is None:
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
    else:
        metadata = existing.get("Metadata", {})
        if (
            int(existing["ContentLength"]) != int(row["size"])
            or metadata.get("sha256") != digest
        ):
            raise RuntimeError(f"refusing to overwrite s3://{BUCKET}/{key}")
    head = s3.head_object(Bucket=BUCKET, Key=key)
    version_id = str(head["VersionId"])
    require_tags(s3, key, version_id)
    receipt = {
        **row,
        "sha256": digest,
        "s3_key": key,
        "s3_uri": f"s3://{BUCKET}/{key}",
        "version_id": version_id,
        "etag": str(head["ETag"]).strip('"'),
        "member_count": len(members),
        "members": members,
    }
    put_json_create_only(s3, receipt_key(split, filename), receipt)
    local_path.unlink()
    return receipt


def annotation_inventory(s3) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split, key in ANNOTATION_KEYS.items():
        response = s3.get_object(Bucket=BUCKET, Key=key)
        body = response["Body"].read()
        rows.append(
            {
                "split": split,
                "s3_key": key,
                "s3_uri": f"s3://{BUCKET}/{key}",
                "version_id": str(response["VersionId"]),
                "size": len(body),
                "etag": str(response["ETag"]).strip('"'),
                "sha256": hashlib.sha256(body).hexdigest(),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("/opt/task586/raw"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--prefetch-split",
        action="append",
        choices=SPLITS,
        default=[],
        help="ingest only these split shards and receipts; do not seal the final manifest",
    )
    parser.add_argument(
        "--partition-count",
        type=int,
        default=1,
        help="divide the selected, sorted shard list into this many disjoint partitions",
    )
    parser.add_argument(
        "--partition-index",
        type=int,
        default=0,
        help="zero-based partition to ingest; partitioned runs do not seal the manifest",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("/opt/task586/raw-manifest.json")
    )
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 12:
        raise SystemExit("--workers must be in [1, 12]")
    if args.partition_count < 1:
        raise SystemExit("--partition-count must be positive")
    if not 0 <= args.partition_index < args.partition_count:
        raise SystemExit("--partition-index must be in [0, partition-count)")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    shards = discover_shards()
    if args.prefetch_split:
        requested = set(args.prefetch_split)
        shards = [row for row in shards if row["split"] in requested]
    shards = [
        row
        for ordinal, row in enumerate(shards)
        if ordinal % args.partition_count == args.partition_index
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(ingest_shard, row, args.work_dir) for row in shards]
        ingested = [future.result() for future in futures]
    ingested.sort(key=lambda row: (SPLITS.index(str(row["split"])), str(row["path"])))

    if args.prefetch_split or args.partition_count > 1:
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "prefetch",
                    "splits": sorted(set(args.prefetch_split), key=SPLITS.index),
                    "partition_count": args.partition_count,
                    "partition_index": args.partition_index,
                    "shard_count": len(ingested),
                    "shard_bytes": sum(int(row["size"]) for row in ingested),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0

    s3 = boto3.client("s3", region_name="us-east-2")
    annotations = annotation_inventory(s3)
    split_summary = {}
    for split in SPLITS:
        split_shards = [row for row in ingested if row["split"] == split]
        video_ids = [
            str(member["video_id"])
            for shard in split_shards
            for member in shard["members"]
        ]
        if len(video_ids) != len(set(video_ids)):
            raise RuntimeError(f"duplicate continuous-video ID in split {split}")
        split_summary[split] = {
            "shard_count": len(split_shards),
            "shard_bytes": sum(int(row["size"]) for row in split_shards),
            "video_count": len(video_ids),
        }

    manifest = {
        "schema_version": "task586-how2sign-raw-manifest/1",
        "task_id": TASK,
        "source_dataset": "How2Sign",
        "official_source": "https://how2sign.github.io/",
        "license": "CC-BY-NC-4.0",
        "mirror_repository": REPOSITORY,
        "mirror_revision": REVISION,
        "raw_prefix": f"s3://{BUCKET}/{RAW_PREFIX}",
        "annotation_objects": annotations,
        "split_summary": split_summary,
        "shards": ingested,
    }
    unsigned_body = canonical_json(manifest)
    manifest["manifest_content_sha256"] = hashlib.sha256(unsigned_body).hexdigest()
    body = canonical_json(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(body)
    manifest_key = RAW_PREFIX + "raw-manifest.json"
    receipt = put_json_create_only(s3, manifest_key, manifest)
    print(
        json.dumps(
            {
                "status": "PASS",
                "manifest": str(args.output),
                "manifest_s3_uri": f"s3://{BUCKET}/{manifest_key}",
                "manifest_sha256": receipt["sha256"],
                "manifest_version_id": receipt["version_id"],
                "shard_count": len(ingested),
                "shard_bytes": sum(int(row["size"]) for row in ingested),
                "split_summary": split_summary,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
