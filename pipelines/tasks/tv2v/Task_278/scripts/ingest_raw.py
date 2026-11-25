#!/usr/bin/env python3
"""Create-only, resumable full-source ABot Raw ingest for Task 278."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError


DATASET = "acvlab/ABot-World-Explorer-500h"
REVISION = "7337b5b5bdd5c7f8ccd83f8c6f4868be84d64c76"
PAYLOAD_COMMIT = "49118ecb23a069abdab522b3cbd1f3d0588d040c"
BUCKET = "__OMNI_TV2V_BUCKET__"
ROOT = "raw/taxonomy/Task_278_action-conditioned_gameplay_stutter_repair_data-pipeline"
OLD_INVENTORY_KEY = f"{ROOT}/_source_inventory.json"
NEW_PREFIX = f"{ROOT}/full-{REVISION}"
PLAN_KEY = f"{NEW_PREFIX}/_raw_ingest_plan.json"
REUSED_INVENTORY_KEY = f"{NEW_PREFIX}/_reused_inventory.json"
MISSING_INVENTORY_KEY = f"{NEW_PREFIX}/_missing_inventory.json"
RAW_MANIFEST_KEY = f"{NEW_PREFIX}/_raw_manifest.json"
BUNDLE_KEY = f"{ROOT}/_source_bundle_full-{REVISION}.json"
HF_ROOT = f"https://huggingface.co/datasets/{DATASET}"
TREE_URL = (
    f"https://huggingface.co/api/datasets/{DATASET}/tree/{REVISION}"
    "?recursive=true&expand=false&limit=1000"
)
RESOLVE_ROOT = f"{HF_ROOT}/resolve/{REVISION}"
USER_AGENT = "task278-full-raw-ingest/1"

EXPECTED_EPISODES = 30_969
EXPECTED_OFFICIAL_OBJECTS = 61_943
EXPECTED_OFFICIAL_BYTES = 2_743_995_719_888
EXPECTED_REUSED_OBJECTS = 12
EXPECTED_REUSED_BYTES = 463_335_990
EXPECTED_MISSING_OBJECTS = 61_931
EXPECTED_MISSING_BYTES = 2_743_532_383_898
EXPECTED_METADATA_SHA256 = (
    "a8a05b7ead0b4b2a04bb0f0592918cd9bb28894c5afa1328aa17a7e5012b90b8"
)
EXPECTED_OTHER_PATHS = {
    ".gitattributes",
    "LICENSE",
    "README.md",
    "meta/abot-world-explorer-poster.png",
    "metadata.jsonl",
}
EXPECTED_OLD_EPISODES = (
    "0006949c46a4494be1f43365691e344c",
    "0006e2c6b857d1ea89684f6df0bcad02",
    "000702ec9c3134bc9847ed3c4a77329d",
    "0007d9d84bdf816ce67bcfa34e229e91",
    "0008560a1374f0a1ae94b33f5810bd95",
)

_LINK_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RECEIPT_LOCK = threading.Lock()


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checksum_b64(sha256: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256)).decode("ascii")


def open_with_retry(url: str, *, timeout: int = 300, attempts: int = 8):
    last: BaseException | None = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            last = error
            if error.code not in {429, 500, 502, 503, 504}:
                raise
        except (TimeoutError, urllib.error.URLError) as error:
            last = error
        if attempt + 1 < attempts:
            time.sleep(min(60, 2 ** attempt))
    assert last is not None
    raise last


def download_verified(url: str, destination: Path, *, size: int, sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    last: BaseException | None = None
    for attempt in range(6):
        try:
            digest = hashlib.sha256()
            observed = 0
            with open_with_retry(url, timeout=600) as response, partial.open("xb") as out:
                while True:
                    block = response.read(4 * 1024 * 1024)
                    if not block:
                        break
                    out.write(block)
                    digest.update(block)
                    observed += len(block)
            if observed != size or digest.hexdigest() != sha256:
                raise ValueError(
                    f"download identity mismatch for {url}: "
                    f"{observed}/{digest.hexdigest()} expected {size}/{sha256}"
                )
            partial.replace(destination)
            return
        except BaseException as error:
            last = error
            partial.unlink(missing_ok=True)
            if attempt + 1 < 6:
                time.sleep(min(60, 2 ** attempt))
    assert last is not None
    raise last


def fetch_tree(state_root: Path) -> list[dict[str, Any]]:
    cache = state_root / "official-tree-files.jsonl"
    if cache.exists():
        return [json.loads(line) for line in cache.read_text().splitlines() if line]
    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    url: str | None = TREE_URL
    pages = 0
    while url:
        with open_with_retry(url, timeout=180) as response:
            page = json.load(response)
            link = response.headers.get("Link", "")
        pages += 1
        for entry in page:
            path = str(entry["path"])
            if path in seen:
                raise ValueError(f"duplicate official tree path: {path}")
            seen.add(path)
            if entry.get("type") == "file":
                files.append(entry)
        match = _LINK_NEXT.search(link)
        url = match.group(1) if match else None
    if pages != 94 or len(files) != EXPECTED_OFFICIAL_OBJECTS:
        raise ValueError(f"official tree census drift: pages={pages}, files={len(files)}")
    cache.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in files),
        encoding="utf-8",
    )
    return files


def fetch_metadata(state_root: Path) -> tuple[list[str], dict[str, tuple[str, str]]]:
    path = state_root / "metadata.jsonl"
    if not path.exists():
        with open_with_retry(f"{RESOLVE_ROOT}/metadata.jsonl", timeout=300) as response:
            body = response.read()
        if sha256_bytes(body) != EXPECTED_METADATA_SHA256:
            raise ValueError("official metadata.jsonl SHA-256 drift")
        path.write_bytes(body)
    if sha256_file(path) != EXPECTED_METADATA_SHA256:
        raise ValueError("cached metadata.jsonl SHA-256 drift")
    order: list[str] = []
    paths: dict[str, tuple[str, str]] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        episode_id = str(row["sample_id"])
        video = str(row["video"]["path"])
        annotation = str(row["annotations"])
        marker = f"@{PAYLOAD_COMMIT}/"
        if marker not in video or f"/resolve/{PAYLOAD_COMMIT}/" not in annotation:
            raise ValueError(f"metadata payload commit drift at line {line_number}")
        video_path = video.split(marker, 1)[1]
        annotation_path = annotation.split(f"/resolve/{PAYLOAD_COMMIT}/", 1)[1]
        expected_tail = f"/{episode_id}"
        if (
            not video_path.endswith(f"{expected_tail}/video.mp4")
            or not annotation_path.endswith(f"{expected_tail}/annotations.tar")
        ):
            raise ValueError(f"metadata path/ID mismatch at line {line_number}")
        if episode_id in paths:
            raise ValueError(f"duplicate metadata sample_id: {episode_id}")
        order.append(episode_id)
        paths[episode_id] = (video_path, annotation_path)
    if len(order) != EXPECTED_EPISODES:
        raise ValueError(f"metadata episode count drift: {len(order)}")
    return order, paths


def lfs_sha256(entry: dict[str, Any]) -> str | None:
    lfs = entry.get("lfs")
    if not isinstance(lfs, dict):
        return None
    oid = str(lfs.get("oid", ""))
    if oid.startswith("sha256:"):
        oid = oid.removeprefix("sha256:")
    return oid if _SHA256.fullmatch(oid) else None


def hash_non_lfs(path: str, state_root: Path, size: int) -> str:
    destination = state_root / "non-lfs" / path
    if destination.exists() and destination.stat().st_size == size:
        return sha256_file(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open_with_retry(f"{RESOLVE_ROOT}/{path}", timeout=300) as response:
        body = response.read()
    if len(body) != size:
        raise ValueError(f"non-LFS object size drift: {path}")
    destination.write_bytes(body)
    return sha256_bytes(body)


def s3_uri(key: str) -> str:
    return f"s3://{BUCKET}/{key}"


def get_old_inventory(
    client,
    *,
    version_id: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], bytes, str]:
    arguments: dict[str, Any] = {"Bucket": BUCKET, "Key": OLD_INVENTORY_KEY}
    if version_id:
        arguments["VersionId"] = version_id
    response = client.get_object(**arguments)
    body = response["Body"].read()
    if expected_sha256 and sha256_bytes(body) != expected_sha256:
        raise ValueError("existing first-five inventory SHA-256 drift")
    value = json.loads(body)
    if (
        value.get("schema_version") != "task278-source-inventory/1"
        or value.get("dataset") != DATASET
        or value.get("revision") != REVISION
        or tuple(value.get("scope", {}).get("episode_ids", [])) != EXPECTED_OLD_EPISODES
    ):
        raise ValueError("existing first-five inventory identity drift")
    observed_version = response.get("VersionId")
    if not isinstance(observed_version, str) or not observed_version:
        raise ValueError("existing first-five inventory has no VersionId")
    if arguments.get("VersionId") and observed_version != arguments["VersionId"]:
        raise ValueError("existing first-five inventory VersionId drift")
    return value, body, observed_version


def verify_remote(client, *, key: str, size: int, sha256: str) -> dict[str, Any]:
    head = client.head_object(Bucket=BUCKET, Key=key, ChecksumMode="ENABLED")
    if (
        int(head["ContentLength"]) != size
        or head.get("ChecksumSHA256") != checksum_b64(sha256)
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != sha256
    ):
        raise ValueError(f"remote identity drift: {s3_uri(key)}")
    version_id = head.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"remote object has no VersionId: {s3_uri(key)}")
    return {
        "version_id": version_id,
        "etag": str(head.get("ETag", "")),
        "server_side_encryption": head.get("ServerSideEncryption"),
    }


def verify_reused(
    client, entry: dict[str, Any], *, version_id: str | None = None
) -> dict[str, Any]:
    key = str(entry["s3_uri"]).split(f"s3://{BUCKET}/", 1)[1]
    arguments: dict[str, Any] = {
        "Bucket": BUCKET,
        "Key": key,
        "ChecksumMode": "ENABLED",
    }
    if version_id:
        arguments["VersionId"] = version_id
    head = client.head_object(**arguments)
    expected = checksum_b64(str(entry["sha256"]))
    if (
        int(head["ContentLength"]) != int(entry["size_bytes"])
        or head.get("ChecksumSHA256") != expected
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError(f"reused identity drift: {entry['s3_uri']}")
    observed_version = head.get("VersionId")
    if not isinstance(observed_version, str) or not observed_version:
        raise ValueError(f"reused object has no VersionId: {entry['s3_uri']}")
    if version_id and observed_version != version_id:
        raise ValueError(f"reused object VersionId drift: {entry['s3_uri']}")
    return {
        "version_id": observed_version,
        "etag": str(head.get("ETag", "")),
        "server_side_encryption": head.get("ServerSideEncryption"),
    }


def build_plan(client, state_root: Path) -> dict[str, Any]:
    plan_path = state_root / "raw-ingest-plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        if plan.get("schema_version") != "task278-raw-ingest-plan/1":
            raise ValueError("cached Raw ingest plan schema drift")
        claimed = plan.get("plan_digest")
        unsigned = dict(plan)
        unsigned.pop("plan_digest", None)
        if claimed != sha256_bytes(canonical_bytes(unsigned)):
            raise ValueError("cached Raw ingest plan digest drift")
        return plan

    order, metadata_paths = fetch_metadata(state_root)
    tree_files = fetch_tree(state_root)
    by_path = {str(entry["path"]): entry for entry in tree_files}
    expected_payload_paths = {
        path for pair in metadata_paths.values() for path in pair
    }
    observed_payload_paths = {
        path
        for path in by_path
        if path.endswith(("/video.mp4", "/annotations.tar"))
    }
    if expected_payload_paths != observed_payload_paths:
        raise ValueError("official metadata/tree payload pairing drift")
    other_paths = set(by_path) - observed_payload_paths
    if other_paths != EXPECTED_OTHER_PATHS:
        raise ValueError(f"official non-payload path drift: {sorted(other_paths)}")

    old_inventory, old_body, old_version = get_old_inventory(client)
    old_by_source_url = {str(row["source_url"]): row for row in old_inventory["objects"]}
    entries: list[dict[str, Any]] = []
    for path in sorted(by_path):
        tree = by_path[path]
        size = int(tree["size"])
        sha256 = lfs_sha256(tree) or hash_non_lfs(path, state_root, size)
        if not _SHA256.fullmatch(sha256):
            raise ValueError(f"official object has no SHA-256 identity: {path}")
        source_url = f"{RESOLVE_ROOT}/{path}"
        episode_id = None
        role = "upstream_document"
        if path.endswith("/video.mp4"):
            episode_id = path.split("/")[-2]
            role = "video"
        elif path.endswith("/annotations.tar"):
            episode_id = path.split("/")[-2]
            role = "annotation_package"
        old = old_by_source_url.get(source_url)
        if old is not None:
            if int(old["size_bytes"]) != size or str(old["sha256"]) != sha256:
                raise ValueError(f"existing Raw disagrees with official tree: {path}")
            storage = "reused-existing"
            target_uri = str(old["s3_uri"])
        else:
            storage = "missing-only-new"
            mapped = path if path.startswith("data/") else f"upstream/{path}"
            target_uri = s3_uri(f"{NEW_PREFIX}/{mapped}")
        row: dict[str, Any] = {
            "relative_path": path,
            "role": role,
            "source_url": source_url,
            "size_bytes": size,
            "sha256": sha256,
            "storage": storage,
            "s3_uri": target_uri,
        }
        if episode_id is not None:
            row["episode_id"] = episode_id
        entries.append(row)

    reused = [row for row in entries if row["storage"] == "reused-existing"]
    missing = [row for row in entries if row["storage"] == "missing-only-new"]
    observed = {
        "official_object_count": len(entries),
        "official_bytes": sum(int(row["size_bytes"]) for row in entries),
        "reused_object_count": len(reused),
        "reused_bytes": sum(int(row["size_bytes"]) for row in reused),
        "missing_object_count": len(missing),
        "missing_bytes": sum(int(row["size_bytes"]) for row in missing),
    }
    expected = {
        "official_object_count": EXPECTED_OFFICIAL_OBJECTS,
        "official_bytes": EXPECTED_OFFICIAL_BYTES,
        "reused_object_count": EXPECTED_REUSED_OBJECTS,
        "reused_bytes": EXPECTED_REUSED_BYTES,
        "missing_object_count": EXPECTED_MISSING_OBJECTS,
        "missing_bytes": EXPECTED_MISSING_BYTES,
    }
    if observed != expected:
        raise ValueError(f"Raw plan total drift: {observed} != {expected}")
    if tuple(order[:5]) != EXPECTED_OLD_EPISODES:
        raise ValueError("existing Raw is not the first five official metadata rows")
    payload_hashes = [
        row["sha256"]
        for row in entries
        if row["role"] in {"video", "annotation_package"}
    ]
    if len(payload_hashes) != len(set(payload_hashes)):
        raise ValueError("official payload tree contains byte-identical duplicates")

    plan = {
        "schema_version": "task278-raw-ingest-plan/1",
        "task_id": "Task_278",
        "dataset": DATASET,
        "revision": REVISION,
        "payload_commit": PAYLOAD_COMMIT,
        "metadata_sha256": EXPECTED_METADATA_SHA256,
        "episode_count": len(order),
        "episode_order": order,
        "old_inventory": {
            "s3_uri": s3_uri(OLD_INVENTORY_KEY),
            "sha256": sha256_bytes(old_body),
            "version_id": old_version,
        },
        "new_prefix": s3_uri(NEW_PREFIX) + "/",
        "totals": observed,
        "objects": entries,
    }
    plan["plan_digest"] = sha256_bytes(canonical_bytes(plan))
    plan_path.write_bytes(canonical_bytes(plan))
    return plan


def put_bytes_create_only(
    client, *, key: str, body: bytes, content_type: str, metadata: dict[str, str]
) -> dict[str, Any]:
    sha256 = sha256_bytes(body)
    try:
        head = client.head_object(Bucket=BUCKET, Key=key, ChecksumMode="ENABLED")
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey"}:
            raise
    else:
        if (
            int(head["ContentLength"]) != len(body)
            or head.get("ChecksumSHA256") != checksum_b64(sha256)
            or head.get("ServerSideEncryption") != "AES256"
        ):
            raise FileExistsError(f"refused manifest collision: {s3_uri(key)}")
        version_id = head.get("VersionId")
        if not isinstance(version_id, str) or not version_id:
            raise ValueError(f"manifest has no VersionId: {s3_uri(key)}")
        return {"version_id": version_id, "sha256": sha256, "bytes": len(body)}
    response = client.put_object(
        Bucket=BUCKET,
        Key=key,
        Body=body,
        ContentType=content_type,
        ServerSideEncryption="AES256",
        ChecksumAlgorithm="SHA256",
        ChecksumSHA256=checksum_b64(sha256),
        Metadata={**metadata, "sha256": sha256, "task-id": "Task_278"},
        IfNoneMatch="*",
    )
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"new manifest has no VersionId: {s3_uri(key)}")
    verified = verify_remote(client, key=key, size=len(body), sha256=sha256)
    if verified["version_id"] != version_id:
        raise ValueError(f"manifest VersionId changed after write: {s3_uri(key)}")
    return {"version_id": version_id, "sha256": sha256, "bytes": len(body)}


def existing_receipts(path: Path) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return values
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line:
            continue
        row = json.loads(line)
        relative_path = str(row["relative_path"])
        if relative_path in values and values[relative_path] != row:
            raise ValueError(f"conflicting receipt at line {line_number}: {relative_path}")
        values[relative_path] = row
    return values


def append_receipt(path: Path, row: dict[str, Any]) -> None:
    encoded = json.dumps(row, sort_keys=True) + "\n"
    with _RECEIPT_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())


def put_file_create_only(client, *, entry: dict[str, Any], path: Path) -> dict[str, Any]:
    key = str(entry["s3_uri"]).split(f"s3://{BUCKET}/", 1)[1]
    size = int(entry["size_bytes"])
    sha256 = str(entry["sha256"])
    try:
        head = client.head_object(Bucket=BUCKET, Key=key, ChecksumMode="ENABLED")
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey"}:
            raise
    else:
        verified = verify_remote(client, key=key, size=size, sha256=sha256)
        return {**verified, "status": "ADOPTED_EXACT_REMOTE"}

    content_type = "application/octet-stream"
    if entry["relative_path"].endswith(".mp4"):
        content_type = "video/mp4"
    elif entry["relative_path"].endswith((".md", ".jsonl", ".gitattributes")):
        content_type = "text/plain; charset=utf-8"
    with path.open("rb") as body:
        try:
            response = client.put_object(
                Bucket=BUCKET,
                Key=key,
                Body=body,
                ContentLength=size,
                ContentType=content_type,
                ServerSideEncryption="AES256",
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=checksum_b64(sha256),
                Metadata={
                    "sha256": sha256,
                    "task-id": "Task_278",
                    "source-revision": REVISION,
                },
                IfNoneMatch="*",
            )
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in {
                "PreconditionFailed",
                "412",
            }:
                raise FileExistsError(f"refused object collision: {s3_uri(key)}") from error
            raise
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"new Raw object has no VersionId: {s3_uri(key)}")
    verified = verify_remote(client, key=key, size=size, sha256=sha256)
    if verified["version_id"] != version_id:
        raise ValueError(f"Raw VersionId changed after write: {s3_uri(key)}")
    return {**verified, "status": "UPLOADED_CREATE_ONLY"}


def process_one(
    client,
    entry: dict[str, Any],
    *,
    scratch: Path,
    receipts_path: Path,
) -> dict[str, Any]:
    name = hashlib.sha256(entry["relative_path"].encode()).hexdigest()
    temporary = scratch / f"{name}.payload"
    try:
        download_verified(
            str(entry["source_url"]),
            temporary,
            size=int(entry["size_bytes"]),
            sha256=str(entry["sha256"]),
        )
        remote = put_file_create_only(client, entry=entry, path=temporary)
        receipt = {
            "schema_version": "task278-raw-object-receipt/1",
            "relative_path": entry["relative_path"],
            "role": entry["role"],
            "s3_uri": entry["s3_uri"],
            "size_bytes": entry["size_bytes"],
            "sha256": entry["sha256"],
            "version_id": remote["version_id"],
            "etag": remote["etag"],
            "status": remote["status"],
        }
        if "episode_id" in entry:
            receipt["episode_id"] = entry["episode_id"]
        append_receipt(receipts_path, receipt)
        return receipt
    finally:
        temporary.unlink(missing_ok=True)


def verify_receipt(client, entry: dict[str, Any], receipt: dict[str, Any]) -> None:
    for key in ("relative_path", "s3_uri", "size_bytes", "sha256"):
        if receipt.get(key) != entry.get(key):
            raise ValueError(f"receipt identity drift for {entry['relative_path']}: {key}")
    key = str(entry["s3_uri"]).split(f"s3://{BUCKET}/", 1)[1]
    verified = verify_remote(
        client,
        key=key,
        size=int(entry["size_bytes"]),
        sha256=str(entry["sha256"]),
    )
    if verified["version_id"] != receipt.get("version_id"):
        raise ValueError(f"receipt VersionId drift: {entry['relative_path']}")


def select_pilot(plan: dict[str, Any]) -> list[dict[str, Any]]:
    reused_episodes = set(EXPECTED_OLD_EPISODES)
    first_missing = next(
        episode for episode in plan["episode_order"] if episode not in reused_episodes
    )
    selected = [
        row
        for row in plan["objects"]
        if row.get("episode_id") == first_missing
        and row["storage"] == "missing-only-new"
    ]
    if len(selected) != 2 or {row["role"] for row in selected} != {
        "video",
        "annotation_package",
    }:
        raise ValueError("pilot does not resolve to one complete missing episode pair")
    return selected


def finalize(
    client, plan: dict[str, Any], receipts: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    missing = [row for row in plan["objects"] if row["storage"] == "missing-only-new"]
    if set(receipts) != {row["relative_path"] for row in missing}:
        raise ValueError("cannot finalize an incomplete missing-only ingest")
    old_inventory, _old_body, old_version = get_old_inventory(
        client,
        version_id=str(plan["old_inventory"]["version_id"]),
        expected_sha256=str(plan["old_inventory"]["sha256"]),
    )
    reused_rows = []
    for entry in old_inventory["objects"]:
        remote = verify_reused(client, entry)
        reused_rows.append(
            {
                **entry,
                "version_id": remote["version_id"],
                "etag": remote["etag"],
                "status": "REUSED_EXACT_VERSION",
            }
        )
    if len(reused_rows) != EXPECTED_REUSED_OBJECTS or sum(
        int(row["size_bytes"]) for row in reused_rows
    ) != EXPECTED_REUSED_BYTES:
        raise ValueError("reused Raw inventory totals drift")
    reused_inventory = {
        "schema_version": "task278-reused-source-inventory/1",
        "task_id": "Task_278",
        "dataset": DATASET,
        "revision": REVISION,
        "payload_commit": PAYLOAD_COMMIT,
        "original_inventory": {
            "s3_uri": plan["old_inventory"]["s3_uri"],
            "sha256": plan["old_inventory"]["sha256"],
            "version_id": old_version,
        },
        "scope": {
            "reused_official_object_count": len(reused_rows),
            "reused_official_bytes": sum(
                int(row["size_bytes"]) for row in reused_rows
            ),
        },
        "objects": reused_rows,
    }
    reused_record = put_bytes_create_only(
        client,
        key=REUSED_INVENTORY_KEY,
        body=canonical_bytes(reused_inventory),
        content_type="application/json",
        metadata={"record-type": "reused-source-inventory"},
    )
    receipt_rows = [receipts[row["relative_path"]] for row in missing]
    missing_inventory = {
        "schema_version": "task278-missing-source-inventory/1",
        "task_id": "Task_278",
        "dataset": DATASET,
        "revision": REVISION,
        "payload_commit": PAYLOAD_COMMIT,
        "plan_digest": plan["plan_digest"],
        "scope": {
            "missing_official_object_count": len(receipt_rows),
            "missing_official_bytes": sum(int(row["size_bytes"]) for row in receipt_rows),
        },
        "objects": receipt_rows,
    }
    missing_body = canonical_bytes(missing_inventory)
    missing_record = put_bytes_create_only(
        client,
        key=MISSING_INVENTORY_KEY,
        body=missing_body,
        content_type="application/json",
        metadata={"record-type": "missing-source-inventory"},
    )
    raw_manifest = {
        "schema_version": "task278-raw-manifest/2",
        "task_id": "Task_278",
        "task_name": "action-conditioned_gameplay_stutter_repair",
        "work_type": "Pipeline",
        "canonical_raw_root": s3_uri(ROOT) + "/",
        "missing_only_prefix": s3_uri(NEW_PREFIX) + "/",
        "upstream": {
            "dataset": DATASET,
            "revision": REVISION,
            "payload_commit": PAYLOAD_COMMIT,
            "license": "Apache-2.0",
            "episode_count": EXPECTED_EPISODES,
        },
        "reuse_boundary": {
            "original_inventory_uri": plan["old_inventory"]["s3_uri"],
            "original_inventory_sha256": plan["old_inventory"]["sha256"],
            "original_inventory_version_id": plan["old_inventory"]["version_id"],
            "version_bound_inventory_uri": s3_uri(REUSED_INVENTORY_KEY),
            "version_bound_inventory_sha256": reused_record["sha256"],
            "version_bound_inventory_version_id": reused_record["version_id"],
            "reused_official_objects": EXPECTED_REUSED_OBJECTS,
            "reused_official_bytes": EXPECTED_REUSED_BYTES,
        },
        "missing_boundary": {
            "inventory_uri": s3_uri(MISSING_INVENTORY_KEY),
            "inventory_sha256": missing_record["sha256"],
            "inventory_version_id": missing_record["version_id"],
            "official_objects": EXPECTED_MISSING_OBJECTS,
            "official_bytes": EXPECTED_MISSING_BYTES,
        },
        "complete_scope": {
            "official_objects": EXPECTED_OFFICIAL_OBJECTS,
            "official_bytes": EXPECTED_OFFICIAL_BYTES,
            "episodes": EXPECTED_EPISODES,
            "complete_episode_pairs": EXPECTED_EPISODES,
        },
        "security": {
            "write_mode": "create-only/no-overwrite",
            "server_side_encryption": "AES256",
            "checksum": "SHA256",
            "immutable_version_ids": True,
            "tar_policy": "exact five-member regular-file allowlist; no extraction",
        },
        "privacy": {
            "media": "simulated game world; no identifiable real people",
            "audio_retained": False,
            "annotation_handling": "untrusted; allowlisted read without extraction",
        },
    }
    raw_body = canonical_bytes(raw_manifest)
    raw_record = put_bytes_create_only(
        client,
        key=RAW_MANIFEST_KEY,
        body=raw_body,
        content_type="application/json",
        metadata={"record-type": "raw-manifest"},
    )
    bundle = {
        "schema_version": "task278-source-bundle/2",
        "task_id": "Task_278",
        "dataset": DATASET,
        "revision": REVISION,
        "payload_commit": PAYLOAD_COMMIT,
        "episode_count": EXPECTED_EPISODES,
        "official_object_count": EXPECTED_OFFICIAL_OBJECTS,
        "official_bytes": EXPECTED_OFFICIAL_BYTES,
        "components": [
            {
                "kind": "reused-existing-first-five",
                "inventory_uri": s3_uri(REUSED_INVENTORY_KEY),
                "inventory_sha256": reused_record["sha256"],
                "inventory_version_id": reused_record["version_id"],
                "original_inventory_uri": plan["old_inventory"]["s3_uri"],
                "original_inventory_sha256": plan["old_inventory"]["sha256"],
                "original_inventory_version_id": plan["old_inventory"]["version_id"],
                "official_object_count": EXPECTED_REUSED_OBJECTS,
                "official_bytes": EXPECTED_REUSED_BYTES,
            },
            {
                "kind": "missing-only-full-remainder",
                "inventory_uri": s3_uri(MISSING_INVENTORY_KEY),
                "inventory_sha256": missing_record["sha256"],
                "inventory_version_id": missing_record["version_id"],
                "raw_manifest_uri": s3_uri(RAW_MANIFEST_KEY),
                "raw_manifest_sha256": raw_record["sha256"],
                "raw_manifest_version_id": raw_record["version_id"],
                "official_object_count": EXPECTED_MISSING_OBJECTS,
                "official_bytes": EXPECTED_MISSING_BYTES,
            },
        ],
    }
    bundle_record = put_bytes_create_only(
        client,
        key=BUNDLE_KEY,
        body=canonical_bytes(bundle),
        content_type="application/json",
        metadata={"record-type": "source-bundle"},
    )
    return {
        "reused_inventory": {
            "uri": s3_uri(REUSED_INVENTORY_KEY),
            **reused_record,
        },
        "missing_inventory": {
            "uri": s3_uri(MISSING_INVENTORY_KEY),
            **missing_record,
        },
        "raw_manifest": {"uri": s3_uri(RAW_MANIFEST_KEY), **raw_record},
        "source_bundle": {"uri": s3_uri(BUNDLE_KEY), **bundle_record},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "all", "verify"), required=True)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--priority-episode",
        action="append",
        default=[],
        help="In all mode, ingest this official episode before the remaining plan; repeatable",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    state_root = args.state_root.resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    scratch = state_root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    receipts_path = state_root / "object-receipts.jsonl"
    client = boto3.client("s3", region_name="us-east-2")
    plan = build_plan(client, state_root)
    plan_body = canonical_bytes(plan)
    put_bytes_create_only(
        client,
        key=PLAN_KEY,
        body=plan_body,
        content_type="application/json",
        metadata={"record-type": "raw-ingest-plan", "plan-digest": plan["plan_digest"]},
    )
    receipts = existing_receipts(receipts_path)
    missing = [row for row in plan["objects"] if row["storage"] == "missing-only-new"]
    for entry in missing:
        receipt = receipts.get(entry["relative_path"])
        if receipt is not None:
            verify_receipt(client, entry, receipt)
    old_inventory, _old_body, _old_version = get_old_inventory(
        client,
        version_id=str(plan["old_inventory"]["version_id"]),
        expected_sha256=str(plan["old_inventory"]["sha256"]),
    )
    for row in old_inventory["objects"]:
        verify_reused(client, row)
    if args.mode == "verify":
        finalized = None
        if len(receipts) == len(missing):
            finalized = finalize(client, plan, receipts)
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "plan_digest": plan["plan_digest"],
                    "planned_missing_objects": len(missing),
                    "verified_receipts": len(receipts),
                    "complete": len(receipts) == len(missing),
                    "finalized_manifests": finalized,
                },
                sort_keys=True,
            )
        )
        return 0

    selected = select_pilot(plan) if args.mode == "pilot" else missing
    if args.mode == "all" and args.priority_episode:
        priority_order = {
            episode_id: index
            for index, episode_id in enumerate(args.priority_episode)
        }
        if len(priority_order) != len(args.priority_episode):
            raise ValueError("priority episode IDs must be unique")
        known_missing_episodes = {
            str(row["episode_id"])
            for row in missing
            if "episode_id" in row
        }
        unknown = set(priority_order) - known_missing_episodes
        if unknown:
            raise ValueError(f"unknown or reused priority episode IDs: {sorted(unknown)}")
        selected = sorted(
            missing,
            key=lambda row: (
                0 if row.get("episode_id") in priority_order else 1,
                priority_order.get(str(row.get("episode_id")), len(priority_order)),
                str(row["relative_path"]),
            ),
        )
    pending = [row for row in selected if row["relative_path"] not in receipts]
    completed = 0
    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for offset in range(0, len(pending), 100):
                batch = pending[offset : offset + 100]
                futures = {
                    executor.submit(
                        process_one,
                        client,
                        row,
                        scratch=scratch,
                        receipts_path=receipts_path,
                    ): row
                    for row in batch
                }
                for future in as_completed(futures):
                    row = futures[future]
                    future.result()
                    completed += 1
                    if completed % 25 == 0 or completed == len(pending):
                        print(
                            json.dumps(
                                {
                                    "event": "progress",
                                    "mode": args.mode,
                                    "completed_this_run": completed,
                                    "pending_this_run": len(pending),
                                    "last_relative_path": row["relative_path"],
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
    receipts = existing_receipts(receipts_path)
    finalized = None
    if args.mode == "all":
        for entry in missing:
            verify_receipt(client, entry, receipts[entry["relative_path"]])
        finalized = finalize(client, plan, receipts)
    shutil.rmtree(scratch)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "result": "PASS",
                "plan_digest": plan["plan_digest"],
                "selected_objects": len(selected),
                "completed_this_run": completed,
                "total_receipts": len(receipts),
                "planned_missing_objects": len(missing),
                "complete": len(receipts) == len(missing),
                "finalized_manifests": finalized,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
