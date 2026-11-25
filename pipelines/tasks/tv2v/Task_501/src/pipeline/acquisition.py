"""Pinned, resumable, create-only Raw acquisition for Task_501."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from .config import (
    DATASET_NAME,
    EXPECTED_CANDIDATES,
    EXPECTED_NEGATIVE_VIDEOS,
    EXPECTED_POSITIVE_VIDEOS,
    EXPECTED_RAW_PAYLOAD_BYTES,
    EXPECTED_VIDEO_BYTES,
    RAW_BUCKET,
    RAW_MANIFEST_KEY,
    RAW_OWNER_TAG,
    RAW_PREFIX,
    SOURCE_DATASET,
    SOURCE_DOCUMENTS,
    SOURCE_LICENSE,
    SOURCE_REVISION,
    SOURCE_SPLIT,
    SOURCE_TREE_SHA,
    SOURCE_URL,
    TASK_ID,
    TASK_NAME,
)


NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')
RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def fetch_bytes(url: str, *, attempts: int = 6) -> bytes:
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task501/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return response.read()
        except Exception as error:
            code = getattr(error, "code", None)
            if attempt + 1 == attempts or (code is not None and code not in RETRYABLE_HTTP):
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_to_path(url: str, destination: Path, *, attempts: int = 6) -> tuple[int, str]:
    for attempt in range(attempts):
        digest = hashlib.sha256()
        total = 0
        request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task501/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response, destination.open("xb") as handle:
                for block in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    handle.write(block)
                    digest.update(block)
                    total += len(block)
            return total, digest.hexdigest()
        except Exception as error:
            destination.unlink(missing_ok=True)
            code = getattr(error, "code", None)
            if attempt + 1 == attempts or (code is not None and code not in RETRYABLE_HTTP):
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _resolve_url(path: str) -> str:
    return (
        f"https://huggingface.co/datasets/{SOURCE_DATASET}/resolve/"
        f"{SOURCE_REVISION}/{quote(path, safe='/')}?download=true"
    )


def source_documents() -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    for path, identity in SOURCE_DOCUMENTS.items():
        payload = fetch_bytes(_resolve_url(path))
        if len(payload) != identity["bytes"] or sha256_bytes(payload) != identity["sha256"]:
            raise ValueError(f"pinned source document drift: {path}")
        result[path] = payload
    return result


def _tree_url(label: str) -> str:
    path = quote(f"train/{label}", safe="")
    query = urlencode({"recursive": "true", "expand": "true", "limit": 100})
    return (
        f"https://huggingface.co/api/datasets/{SOURCE_DATASET}/tree/"
        f"{SOURCE_REVISION}/{path}?{query}"
    )


def _metadata_rows(payload: bytes, label: str) -> dict[str, dict[str, str]]:
    text = payload.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    required = {
        "file_name", "time_of_event", "time_of_alert", "light_conditions",
        "weather", "scene", "time_to_accident",
    }
    if reader.fieldnames is None or set(reader.fieldnames) != required:
        raise ValueError(f"unexpected {label} metadata columns")
    result: dict[str, dict[str, str]] = {}
    for row in reader:
        file_name = row["file_name"].strip()
        if not re.fullmatch(r"[0-9]+\.mp4", file_name) or file_name in result:
            raise ValueError(f"invalid or duplicate {label} file_name: {file_name}")
        event = row["time_of_event"].strip()
        if label == "positive":
            if not event or float(event) <= 3.0:
                raise ValueError(f"positive event cannot support the three-second window: {file_name}")
        elif event:
            raise ValueError(f"negative row unexpectedly has time_of_event: {file_name}")
        result[file_name] = {key: (value or "").strip() for key, value in row.items()}
    return result


def source_tree(documents: dict[str, bytes]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    videos: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    seen_paths: set[str] = set()
    for label in ("negative", "positive"):
        metadata = _metadata_rows(documents[f"train/{label}/metadata.csv"], label)
        url: str | None = _tree_url(label)
        observed: dict[str, dict[str, Any]] = {}
        while url is not None:
            request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task501/0.1"})
            with urllib.request.urlopen(request, timeout=180) as response:
                rows = json.loads(response.read())
                link = response.headers.get("Link", "")
            for row in rows:
                path = row.get("path", "")
                if row.get("type") != "file" or not path.endswith(".mp4"):
                    continue
                if path in seen_paths or Path(path).parent.as_posix() != f"train/{label}":
                    raise ValueError(f"duplicate or misplaced source path: {path}")
                lfs = row.get("lfs")
                if (
                    not isinstance(lfs, dict)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(lfs.get("oid", "")))
                    or not isinstance(row.get("size"), int)
                    or row["size"] <= 0
                    or row["size"] != lfs.get("size")
                ):
                    raise ValueError(f"invalid Hugging Face LFS identity: {path}")
                observed[Path(path).name] = row
                seen_paths.add(path)
            match = NEXT_LINK.search(link)
            url = match.group(1) if match else None
        if set(observed) != set(metadata):
            raise ValueError(f"{label} metadata/video pairing drift")
        counts[label] = len(observed)
        for file_name in sorted(observed):
            row = observed[file_name]
            annotation = metadata[file_name]
            videos.append({
                "label": label,
                "file_name": file_name,
                "time_of_event_seconds": (
                    float(annotation["time_of_event"]) if label == "positive" else None
                ),
                "annotation": annotation,
                "upstream_path": row["path"],
                "upstream_git_oid": row["oid"],
                "upstream_lfs_oid": row["lfs"]["oid"],
                "bytes": row["size"],
                "sha256": row["lfs"]["oid"],
                "key": f"{RAW_PREFIX}{row['path']}",
            })
    return videos, counts


def build_source_plan() -> dict[str, Any]:
    documents = source_documents()
    videos, counts = source_tree(documents)
    video_bytes = sum(item["bytes"] for item in videos)
    payload_bytes = video_bytes + sum(len(value) for value in documents.values())
    if counts != {"negative": EXPECTED_NEGATIVE_VIDEOS, "positive": EXPECTED_POSITIVE_VIDEOS}:
        raise ValueError("Nexar train class count drift")
    if len(videos) != EXPECTED_CANDIDATES or video_bytes != EXPECTED_VIDEO_BYTES:
        raise ValueError("Nexar train video identity drift")
    if len({item["sha256"] for item in videos}) != EXPECTED_CANDIDATES:
        raise ValueError("Nexar train video LFS identity is not unique")
    if payload_bytes != EXPECTED_RAW_PAYLOAD_BYTES:
        raise ValueError("Task_501 Raw payload byte count drift")
    return {"documents_payload": documents, "videos": videos, "counts": counts, "payload_bytes": payload_bytes}


def _not_found(error: Exception) -> bool:
    response = getattr(error, "response", {})
    return response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}


def _current_version(s3: Any, key: str) -> str | None:
    from botocore.exceptions import ClientError
    try:
        head = s3.head_object(Bucket=RAW_BUCKET, Key=key)
    except ClientError as error:
        if _not_found(error):
            return None
        raise
    version_id = head.get("VersionId")
    if not isinstance(version_id, str) or not version_id or version_id == "null":
        raise ValueError(f"Raw object is not versioned: {key}")
    return version_id


def _readback_record(
    s3: Any, *, key: str, version_id: str, expected_bytes: int, expected_sha256: str,
) -> dict[str, Any]:
    head = s3.head_object(Bucket=RAW_BUCKET, Key=key, VersionId=version_id, ChecksumMode="ENABLED")
    if head.get("VersionId") != version_id or head.get("ContentLength") != expected_bytes:
        raise ValueError(f"Raw size/VersionId readback mismatch: {key}")
    if head.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"Raw object is not AES256 encrypted: {key}")
    if head.get("Metadata", {}).get("sha256") != expected_sha256:
        raise ValueError(f"Raw SHA metadata mismatch: {key}")
    checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if head.get("ChecksumSHA256") not in {None, checksum}:
        raise ValueError(f"Raw checksum header mismatch: {key}")
    tags = {
        item["Key"]: item["Value"]
        for item in s3.get_object_tagging(Bucket=RAW_BUCKET, Key=key, VersionId=version_id).get("TagSet", [])
    }
    if tags.get("Owner") != RAW_OWNER_TAG or tags.get("Task") != TASK_ID or tags.get("Stage") != "Raw":
        raise ValueError(f"Raw object tags mismatch: {key}")
    response = s3.get_object(Bucket=RAW_BUCKET, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    total = 0
    with response["Body"] as body:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            digest.update(block)
            total += len(block)
    if total != expected_bytes or digest.hexdigest() != expected_sha256:
        raise ValueError(f"Raw exact-version content mismatch: {key}")
    return {"key": key, "version_id": version_id, "bytes": total, "sha256": expected_sha256}


def _put_create_only(
    s3: Any, *, key: str, body: Any, size: int, sha256: str,
    content_type: str, source_kind: str,
) -> dict[str, Any]:
    from botocore.exceptions import ClientError
    existing = _current_version(s3, key)
    if existing is not None:
        return {**_readback_record(s3, key=key, version_id=existing, expected_bytes=size, expected_sha256=sha256), "created": False}
    try:
        response = s3.put_object(
            Bucket=RAW_BUCKET, Key=key, Body=body, ContentLength=size,
            ContentType=content_type, IfNoneMatch="*", ServerSideEncryption="AES256",
            ChecksumSHA256=base64.b64encode(bytes.fromhex(sha256)).decode("ascii"),
            Metadata={"sha256": sha256, "source-kind": source_kind, "source-revision": SOURCE_REVISION},
            Tagging=urlencode({"Owner": RAW_OWNER_TAG, "Task": TASK_ID, "Stage": "Raw"}),
        )
        version_id = response.get("VersionId")
        created = True
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "412", "ConditionalRequestConflict"}:
            raise
        version_id = _current_version(s3, key)
        created = False
    if not isinstance(version_id, str) or not version_id or version_id == "null":
        raise ValueError(f"create-only PUT returned no VersionId: {key}")
    return {**_readback_record(s3, key=key, version_id=version_id, expected_bytes=size, expected_sha256=sha256), "created": created}


def ingest_document(s3: Any, path: str, payload: bytes) -> dict[str, Any]:
    identity = SOURCE_DOCUMENTS[path]
    content_type = "text/csv" if path.endswith(".csv") else "text/plain; charset=utf-8"
    record = _put_create_only(
        s3, key=f"{RAW_PREFIX}{path}", body=payload, size=identity["bytes"],
        sha256=identity["sha256"], content_type=content_type, source_kind="source-document",
    )
    return {"upstream_path": path, "source_url": _resolve_url(path), **{key: record[key] for key in ("key", "version_id", "bytes", "sha256")}}


def ingest_video(s3: Any, record: dict[str, Any], scratch_root: Path) -> dict[str, Any]:
    current = _current_version(s3, record["key"])
    if current is not None:
        verified = _readback_record(
            s3, key=record["key"], version_id=current,
            expected_bytes=record["bytes"], expected_sha256=record["sha256"],
        )
        return {**record, "version_id": verified["version_id"], "created": False}
    descriptor, name = tempfile.mkstemp(prefix=f"task501-{record['sha256'][:12]}-", suffix=".mp4", dir=scratch_root)
    os.close(descriptor)
    path = Path(name)
    path.unlink()
    try:
        size, digest = fetch_to_path(_resolve_url(record["upstream_path"]), path)
        if size != record["bytes"] or digest != record["sha256"]:
            raise ValueError(f"Hugging Face LFS download drift: {record['upstream_path']}")
        with path.open("rb") as body:
            uploaded = _put_create_only(
                s3, key=record["key"], body=body, size=size, sha256=digest,
                content_type="video/mp4", source_kind="train-video",
            )
    finally:
        path.unlink(missing_ok=True)
    return {**record, "version_id": uploaded["version_id"], "created": uploaded["created"]}


def _list_prefix_keys(s3: Any) -> list[str]:
    paginator = s3.get_paginator("list_objects_v2")
    return sorted(
        item["Key"]
        for page in paginator.paginate(Bucket=RAW_BUCKET, Prefix=RAW_PREFIX)
        for item in page.get("Contents", [])
    )


def apply_source_plan(plan: dict[str, Any], *, workers: int, manifest_output: Path | None) -> dict[str, Any]:
    import boto3
    from botocore.config import Config
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    s3 = boto3.client("s3", region_name="us-east-2", config=Config(retries={"max_attempts": 8, "mode": "standard"}))
    expected_payload = {
        *(f"{RAW_PREFIX}{path}" for path in SOURCE_DOCUMENTS),
        *(item["key"] for item in plan["videos"]),
    }
    unexpected = set(_list_prefix_keys(s3)) - expected_payload - {RAW_MANIFEST_KEY}
    if unexpected:
        raise ValueError(f"unexpected existing keys under the exact Task_501 source-v1 prefix: {len(unexpected)}")
    documents = [ingest_document(s3, path, plan["documents_payload"][path]) for path in SOURCE_DOCUMENTS]
    scratch_root = Path(tempfile.mkdtemp(prefix="task501-raw-ingest-"))
    try:
        videos = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, result in enumerate(executor.map(lambda item: ingest_video(s3, item, scratch_root), plan["videos"]), 1):
                videos.append(result)
                if index % 25 == 0 or index == len(plan["videos"]):
                    print(json.dumps({"event": "raw_ingest_progress", "completed_videos": index, "total_videos": len(plan["videos"])}), flush=True)
    finally:
        scratch_root.rmdir()
    stable_videos = [
        {key: item[key] for key in (
            "label", "file_name", "time_of_event_seconds", "annotation", "upstream_path",
            "upstream_git_oid", "upstream_lfs_oid", "key", "version_id", "bytes", "sha256",
        )}
        for item in videos
    ]
    unsigned = {
        "schema_version": "task501-raw-source-manifest/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source": {
            "dataset": DATASET_NAME, "dataset_repository": SOURCE_DATASET,
            "official_url": SOURCE_URL, "revision": SOURCE_REVISION,
            "tree_sha": SOURCE_TREE_SHA, "split": SOURCE_SPLIT,
        },
        "rights": {
            "license": SOURCE_LICENSE,
            "license_file_sha256": SOURCE_DOCUMENTS["LICENSE"]["sha256"],
            "attribution_required": True,
            "resale_prohibited": True,
            "ethical_use_restrictions": True,
            "commercial_clearance": False,
        },
        "privacy": {
            "content": "forward-facing public-road dashcam video",
            "possible_personal_data": "faces and license plates may be visible",
            "disposition": "retain source framing; no identity inference or re-identification; restricted review distribution",
        },
        "counts": {
            "positive_videos": plan["counts"]["positive"],
            "negative_videos": plan["counts"]["negative"],
            "candidate_videos": len(stable_videos),
            "document_objects": len(documents),
            "raw_payload_objects": len(stable_videos) + len(documents),
            "raw_payload_bytes": plan["payload_bytes"],
        },
        "ordering": "ascending (label, file_name), with labels negative then positive",
        "documents": documents,
        "videos": stable_videos,
    }
    logical_digest = sha256_bytes(canonical_bytes(unsigned))
    manifest = {**unsigned, "manifest_digest_sha256": logical_digest}
    encoded = canonical_bytes(manifest)
    manifest_record = _put_create_only(
        s3, key=RAW_MANIFEST_KEY, body=encoded, size=len(encoded), sha256=sha256_bytes(encoded),
        content_type="application/json", source_kind="raw-source-manifest",
    )
    if manifest_output is not None:
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        with manifest_output.open("xb") as handle:
            handle.write(encoded)
    after = set(_list_prefix_keys(s3))
    if after != expected_payload | {RAW_MANIFEST_KEY}:
        raise ValueError("Task_501 Raw prefix differs from its committed inventory")
    return {
        "status": "PASS", "mutation": "create-only", "manifest_key": RAW_MANIFEST_KEY,
        "manifest_version_id": manifest_record["version_id"],
        "manifest_digest_sha256": logical_digest,
        "manifest_object_sha256": sha256_bytes(encoded),
        "raw_payload_objects": len(expected_payload), "raw_payload_bytes": plan["payload_bytes"],
        "prefix_object_count": len(after),
        "created_video_objects": sum(bool(item["created"]) for item in videos),
        "reused_video_objects": sum(not bool(item["created"]) for item in videos),
    }


def plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "PLANNED", "mutation": "none", "task": TASK_ID,
        "raw_prefix": f"s3://{RAW_BUCKET}/{RAW_PREFIX}",
        "video_objects": len(plan["videos"]), "document_objects": len(SOURCE_DOCUMENTS),
        "raw_payload_bytes": plan["payload_bytes"], "class_counts": plan["counts"],
        "policy": "create-only; no overwrite; no delete",
    }
