#!/usr/bin/env python3
"""Stage and bind the four Gate B LAIA weather-pair archives create-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET, CLEAR_RAW_PREFIX, EXPECTED_GROUPS, EXPECTED_PAIRED_FRAMES,
    EXPECTED_SAMPLES, OFFICIAL_PACKAGE_ROOT, OWNER_TAG_VALUE, RAIN_RAW_PREFIX,
    REGION, TASK_ID, clear_archive_name, rain_archive_name,
)
from src.pipeline.inventory import INVENTORY_SCHEMA  # noqa: E402
from src.pipeline.media import sha256_file  # noqa: E402

SOURCE_IDS = (
    "D001_Town04_R03",
    "D001_Town10_R01",
    "D017_Town01_R01",
    "D031_Town06_R01",
)
TASK6_INDEX = (
    REPOSITORY_ROOT
    / "pipelines/ready/Task_6_autonomous_driving_object_recognition_data-pipeline/src/pipeline/refined_raw_index.json"
)


def _download_http(url: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task585/0.1"})
    with urllib.request.urlopen(request, timeout=180) as source, temporary.open("xb") as target:
        while True:
            chunk = source.read(8 * 1024 * 1024)
            if not chunk:
                break
            target.write(chunk)
    os.replace(temporary, destination)


def _download_s3(client: Any, *, key: str, version_id: str, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("xb") as target:
        client.download_fileobj(BUCKET, key, target, ExtraArgs={"VersionId": version_id})
    os.replace(temporary, destination)


def _head_or_none(client: Any, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _stage_rain(client: Any, *, path: Path, key: str, sha256: str, official_url: str) -> dict[str, Any]:
    existing = _head_or_none(client, key)
    if existing is None:
        lock_key = RAIN_RAW_PREFIX + "_locks/" + Path(key).name + ".lock"
        try:
            client.put_object(
                Bucket=BUCKET, Key=lock_key, Body=(sha256 + "\n").encode("ascii"),
                ContentLength=65, ServerSideEncryption="AES256", IfNoneMatch="*",
                Metadata={"sha256": sha256, "destination-key": key},
                Tagging=f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}&Stage=RawLock",
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412"}:
                raise
            lock = client.head_object(Bucket=BUCKET, Key=lock_key)
            if lock.get("Metadata", {}).get("sha256") != sha256:
                raise ValueError(f"Raw creation lock binds a different digest: {key}")
        if _head_or_none(client, key) is not None:
            raise FileExistsError(f"destination appeared after Raw lock acquisition: {key}")
        client.upload_file(
            str(path), BUCKET, key,
            ExtraArgs={
                "ServerSideEncryption": "AES256",
                "Metadata": {"sha256": sha256, "official-url": official_url},
                "Tagging": f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}&Stage=Raw",
            },
            Config=TransferConfig(
                multipart_threshold=64 * 1024**2,
                multipart_chunksize=64 * 1024**2,
                max_concurrency=8,
                use_threads=True,
            ),
        )
    response = client.head_object(Bucket=BUCKET, Key=key)
    version_id = response.get("VersionId")
    if response["ContentLength"] != path.stat().st_size:
        raise ValueError(f"existing Rain Raw size differs: {key}")
    metadata = response.get("Metadata", {})
    if metadata.get("sha256") != sha256:
        raise ValueError(f"existing Rain Raw SHA-256 metadata differs: {key}")
    tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(Bucket=BUCKET, Key=key, VersionId=version_id)["TagSet"]
    }
    if tags.get("Owner") != OWNER_TAG_VALUE or tags.get("Task") != TASK_ID:
        raise ValueError(f"existing Rain Raw ownership tags differ: {key}")
    return response


def _identity(key: str, head: dict[str, Any], sha256: str) -> dict[str, Any]:
    return {
        "bucket": BUCKET,
        "key": key,
        "version_id": head["VersionId"],
        "size": int(head["ContentLength"]),
        "etag": str(head["ETag"]).strip('"'),
        "sha256": sha256,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=TASK_ROOT / "source_manifests/gate_b_source_inventory.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {args.output}")
    args.cache_root.mkdir(parents=True, exist_ok=True)
    index = json.loads(TASK6_INDEX.read_text(encoding="utf-8"))
    all_groups = sorted((row for row in index["groups"] if row["dataset"] == "laia"), key=lambda row: row["source_id"])
    first_ordinals: dict[str, int] = {}
    ordinal = 0
    for row in all_groups:
        first_ordinals[row["source_id"]] = ordinal
        ordinal += int(row["frame_count"]) // 81
    selected = {row["source_id"]: row for row in all_groups if row["source_id"] in SOURCE_IDS}
    if set(selected) != set(SOURCE_IDS) or ordinal != EXPECTED_SAMPLES:
        raise ValueError("Task 6 LAIA structural inventory differs from Task 585")
    client = boto3.client(
        "s3", region_name=REGION,
        config=Config(read_timeout=180, retries={"max_attempts": 8, "mode": "adaptive"}),
    )
    jobs: list[tuple[str, str, str, str, Path, dict[str, Any]]] = []
    for source_id in SOURCE_IDS:
        clear_key = CLEAR_RAW_PREFIX + clear_archive_name(source_id)
        clear_head = client.head_object(Bucket=BUCKET, Key=clear_key)
        clear_path = args.cache_root / clear_archive_name(source_id)
        rain_url = OFFICIAL_PACKAGE_ROOT + rain_archive_name(source_id)
        rain_path = args.cache_root / rain_archive_name(source_id)
        jobs.append((source_id, "clear", clear_key, clear_head["VersionId"], clear_path, clear_head))
        jobs.append((source_id, "rain", rain_url, "", rain_path, {}))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {}
        for source_id, role, location, version_id, path, _ in jobs:
            if role == "clear":
                future = pool.submit(_download_s3, client, key=location, version_id=version_id, destination=path)
            else:
                future = pool.submit(_download_http, location, path)
            futures[future] = (source_id, role, path)
        for future in as_completed(futures):
            future.result()
            source_id, role, path = futures[future]
            print(f"downloaded {source_id} {role}: {path.stat().st_size} bytes", flush=True)
    groups: list[dict[str, Any]] = []
    for source_id in SOURCE_IDS:
        row = selected[source_id]
        clear_key = CLEAR_RAW_PREFIX + clear_archive_name(source_id)
        clear_head = client.head_object(Bucket=BUCKET, Key=clear_key)
        clear_path = args.cache_root / clear_archive_name(source_id)
        if clear_path.stat().st_size != clear_head["ContentLength"]:
            raise ValueError(f"ClearNoon download size differs: {source_id}")
        clear_sha = sha256_file(clear_path)
        rain_url = OFFICIAL_PACKAGE_ROOT + rain_archive_name(source_id)
        rain_path = args.cache_root / rain_archive_name(source_id)
        rain_sha = sha256_file(rain_path)
        rain_key = RAIN_RAW_PREFIX + rain_archive_name(source_id)
        rain_head = _stage_rain(
            client, path=rain_path, key=rain_key, sha256=rain_sha, official_url=rain_url,
        )
        groups.append({
            "source_id": source_id,
            "frame_count": int(row["frame_count"]),
            "first_ordinal": first_ordinals[source_id],
            "official_rain_url": rain_url,
            "clear": _identity(clear_key, clear_head, clear_sha),
            "rain": _identity(rain_key, rain_head, rain_sha),
        })
        print(f"verified {source_id}", flush=True)
    encoded = json.dumps(groups, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload = {
        "schema": INVENTORY_SCHEMA,
        "scope": "gate-b-validation",
        "expected_full_groups": EXPECTED_GROUPS,
        "expected_full_frames": EXPECTED_PAIRED_FRAMES,
        "expected_full_samples": EXPECTED_SAMPLES,
        "selected_groups": len(groups),
        "groups_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        "groups": groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
