"""Pinned, create-only FineGym Raw acquisition for Task_498."""

from __future__ import annotations

import base64
import hashlib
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
    EXPECTED_ANNOTATION_OBJECTS,
    EXPECTED_ELIGIBLE_SUBACTIONS,
    EXPECTED_RAW_PAYLOAD_BYTES,
    MIRROR_DATASET,
    MIRROR_PARTS,
    MIRROR_REVISION,
    MIRROR_RGB_ROOT,
    OFFICIAL_ANNOTATION_BASE,
    OFFICIAL_ANNOTATIONS,
    OFFICIAL_DATASET_URL,
    RAW_BUCKET,
    RAW_MANIFEST_KEY,
    RAW_OWNER_TAG,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
)
from .source import canonical_bytes, derive_eligible_subactions, sha256_bytes


NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')
RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


def fetch_bytes(url: str, *, attempts: int = 5) -> bytes:
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task498/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except Exception as error:
            code = getattr(error, "code", None)
            if attempt + 1 == attempts or (code is not None and code not in RETRYABLE_HTTP):
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_to_path(url: str, destination: Path, *, attempts: int = 5) -> tuple[int, str]:
    for attempt in range(attempts):
        digest = hashlib.sha256()
        total = 0
        request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task498/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response, destination.open("xb") as handle:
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


def annotation_payloads() -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    for name, identity in OFFICIAL_ANNOTATIONS.items():
        payload = fetch_bytes(f"{OFFICIAL_ANNOTATION_BASE}/{name}")
        if len(payload) != identity["bytes"] or sha256_bytes(payload) != identity["sha256"]:
            raise ValueError(f"official FineGym annotation drift: {name}")
        result[name] = payload
    return result


def _tree_url(part: str) -> str:
    path = quote(f"{MIRROR_RGB_ROOT}/{part}", safe="")
    query = urlencode({"recursive": "true", "blobs": "true", "limit": 1000})
    return (
        f"https://huggingface.co/api/datasets/{MIRROR_DATASET}/tree/"
        f"{MIRROR_REVISION}/{path}?{query}"
    )


def mirror_tree() -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    result: dict[str, dict[str, Any]] = {}
    part_counts: dict[str, int] = {}
    for part in MIRROR_PARTS:
        url: str | None = _tree_url(part)
        count = 0
        while url is not None:
            request = urllib.request.Request(url, headers={"User-Agent": "tv2v-task498/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                rows = json.loads(response.read())
                link = response.headers.get("Link", "")
            for row in rows:
                if row.get("type") != "file" or not row.get("path", "").endswith(".mp4"):
                    continue
                path = row["path"]
                clip_id = Path(path).stem
                lfs = row.get("lfs")
                if (
                    not isinstance(lfs, dict)
                    or not isinstance(lfs.get("oid"), str)
                    or not re.fullmatch(r"[0-9a-f]{64}", lfs["oid"])
                    or not isinstance(row.get("size"), int)
                    or row["size"] <= 0
                    or row["size"] != lfs.get("size")
                ):
                    raise ValueError(f"invalid Hugging Face LFS identity: {path}")
                if clip_id in result:
                    raise ValueError(f"duplicate mirrored clip ID: {clip_id}")
                result[clip_id] = row
                count += 1
            match = NEXT_LINK.search(link)
            url = match.group(1) if match else None
        part_counts[part] = count
    if sum(part_counts.values()) != 39_092:
        raise ValueError("FineGym mirror RGB clip count drift")
    return result, part_counts


def build_source_plan() -> dict[str, Any]:
    annotations = annotation_payloads()
    eligible = derive_eligible_subactions(
        annotations["finegym_annotation_info_v1.1.json"],
        annotations["gym288_train_element_v1.1.txt"],
        annotations["gym288_categories.txt"],
    )
    tree, part_counts = mirror_tree()
    wanted = {item["clip_id"] for item in eligible}
    missing = sorted(wanted - set(tree))
    if missing:
        raise ValueError(f"FineGym mirror is missing {len(missing)} eligible clips")
    clips = []
    for item in eligible:
        row = tree[item["clip_id"]]
        clips.append(
            {
                "clip_id": item["clip_id"],
                "upstream_path": row["path"],
                "upstream_git_oid": row["oid"],
                "upstream_lfs_oid": row["lfs"]["oid"],
                "bytes": row["size"],
                "sha256": row["lfs"]["oid"],
                "key": f"{RAW_PREFIX}rgb_subactions/{item['clip_id']}.mp4",
            }
        )
    payload_bytes = sum(item["bytes"] for item in clips) + sum(
        item["bytes"] for item in OFFICIAL_ANNOTATIONS.values()
    )
    if len(clips) != EXPECTED_ELIGIBLE_SUBACTIONS or payload_bytes != EXPECTED_RAW_PAYLOAD_BYTES:
        raise ValueError("Task_498 planned Raw identity drift")
    return {
        "annotations_payload": annotations,
        "eligible_subactions": eligible,
        "clips": clips,
        "mirror_part_file_counts": part_counts,
        "mirror_rgb_file_count": len(tree),
        "payload_bytes": payload_bytes,
    }


def _not_found(error: Exception) -> bool:
    response = getattr(error, "response", {})
    return response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}


def _readback_record(
    s3: Any,
    *,
    key: str,
    version_id: str,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, Any]:
    head = s3.head_object(Bucket=RAW_BUCKET, Key=key, VersionId=version_id, ChecksumMode="ENABLED")
    if head.get("VersionId") != version_id or head.get("ContentLength") != expected_bytes:
        raise ValueError(f"Raw size/VersionId readback mismatch: {key}")
    if head.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"Raw object is not AES256 encrypted: {key}")
    if head.get("Metadata", {}).get("sha256") != expected_sha256:
        raise ValueError(f"Raw object SHA metadata mismatch: {key}")
    expected_checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if head.get("ChecksumSHA256") not in {None, expected_checksum}:
        raise ValueError(f"Raw object checksum header mismatch: {key}")
    tag_response = s3.get_object_tagging(Bucket=RAW_BUCKET, Key=key, VersionId=version_id)
    tags = {item["Key"]: item["Value"] for item in tag_response.get("TagSet", [])}
    required_tags = {"Owner": RAW_OWNER_TAG, "Task": TASK_ID, "Stage": "Raw"}
    if any(tags.get(name) != value for name, value in required_tags.items()):
        raise ValueError(f"Raw object tags mismatch: {key}")
    response = s3.get_object(Bucket=RAW_BUCKET, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    total = 0
    with response["Body"] as body:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            digest.update(block)
            total += len(block)
    if total != expected_bytes or digest.hexdigest() != expected_sha256:
        raise ValueError(f"Raw exact-version content readback mismatch: {key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": total,
        "sha256": expected_sha256,
    }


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
        raise ValueError(f"Raw bucket object is not versioned: {key}")
    return version_id


def _put_create_only(
    s3: Any,
    *,
    key: str,
    body: Any,
    size: int,
    sha256: str,
    content_type: str,
    source_kind: str,
) -> dict[str, Any]:
    from botocore.exceptions import ClientError

    existing_version = _current_version(s3, key)
    if existing_version is not None:
        return {
            **_readback_record(
                s3,
                key=key,
                version_id=existing_version,
                expected_bytes=size,
                expected_sha256=sha256,
            ),
            "created": False,
        }
    request = {
        "Bucket": RAW_BUCKET,
        "Key": key,
        "Body": body,
        "ContentLength": size,
        "ContentType": content_type,
        "IfNoneMatch": "*",
        "ServerSideEncryption": "AES256",
        "ChecksumSHA256": base64.b64encode(bytes.fromhex(sha256)).decode("ascii"),
        "Metadata": {
            "sha256": sha256,
            "source-kind": source_kind,
            "source-revision": MIRROR_REVISION,
        },
        "Tagging": urlencode({"Owner": RAW_OWNER_TAG, "Task": TASK_ID, "Stage": "Raw"}),
    }
    try:
        response = s3.put_object(**request)
        version_id = response.get("VersionId")
        created = True
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if code not in {"PreconditionFailed", "412", "ConditionalRequestConflict"}:
            raise
        version_id = _current_version(s3, key)
        created = False
    if not isinstance(version_id, str) or not version_id or version_id == "null":
        raise ValueError(f"create-only Raw PUT returned no VersionId: {key}")
    return {
        **_readback_record(
            s3,
            key=key,
            version_id=version_id,
            expected_bytes=size,
            expected_sha256=sha256,
        ),
        "created": created,
    }


def _annotation_content_type(name: str) -> str:
    return "application/json" if name.endswith(".json") else "text/plain; charset=utf-8"


def ingest_annotation(s3: Any, name: str, payload: bytes) -> dict[str, Any]:
    identity = OFFICIAL_ANNOTATIONS[name]
    key = f"{RAW_PREFIX}annotations/{name}"
    record = _put_create_only(
        s3,
        key=key,
        body=payload,
        size=identity["bytes"],
        sha256=identity["sha256"],
        content_type=_annotation_content_type(name),
        source_kind="official-annotation",
    )
    return {
        "name": name,
        "source_url": f"{OFFICIAL_ANNOTATION_BASE}/{name}",
        **{key: record[key] for key in ("key", "version_id", "bytes", "sha256")},
    }


def ingest_clip(s3: Any, record: dict[str, Any], scratch_root: Path) -> dict[str, Any]:
    current = _current_version(s3, record["key"])
    if current is not None:
        verified = _readback_record(
            s3,
            key=record["key"],
            version_id=current,
            expected_bytes=record["bytes"],
            expected_sha256=record["sha256"],
        )
        return {**record, "version_id": verified["version_id"], "created": False}
    descriptor, name = tempfile.mkstemp(prefix=f"task498-{record['sha256'][:12]}-", suffix=".mp4", dir=scratch_root)
    os.close(descriptor)
    path = Path(name)
    path.unlink()
    source_url = (
        f"https://huggingface.co/datasets/{MIRROR_DATASET}/resolve/"
        f"{MIRROR_REVISION}/{quote(record['upstream_path'], safe='/')}?download=true"
    )
    try:
        size, sha256 = fetch_to_path(source_url, path)
        if size != record["bytes"] or sha256 != record["sha256"]:
            raise ValueError(f"Hugging Face LFS download drift: {record['clip_id']}")
        with path.open("rb") as body:
            uploaded = _put_create_only(
                s3,
                key=record["key"],
                body=body,
                size=size,
                sha256=sha256,
                content_type="video/mp4",
                source_kind="rgb-subaction",
            )
    finally:
        path.unlink(missing_ok=True)
    return {**record, "version_id": uploaded["version_id"], "created": uploaded["created"]}


def _list_prefix_keys(s3: Any) -> list[str]:
    paginator = s3.get_paginator("list_objects_v2")
    result: list[str] = []
    for page in paginator.paginate(Bucket=RAW_BUCKET, Prefix=RAW_PREFIX):
        result.extend(item["Key"] for item in page.get("Contents", []))
    return sorted(result)


def apply_source_plan(plan: dict[str, Any], *, workers: int, manifest_output: Path | None) -> dict[str, Any]:
    import boto3
    from botocore.config import Config

    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    s3 = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(retries={"max_attempts": 8, "mode": "standard"}),
    )
    expected_payload_keys = {
        *(f"{RAW_PREFIX}annotations/{name}" for name in OFFICIAL_ANNOTATIONS),
        *(item["key"] for item in plan["clips"]),
    }
    before = set(_list_prefix_keys(s3))
    unexpected = before - expected_payload_keys - {RAW_MANIFEST_KEY}
    if unexpected:
        raise ValueError(f"unexpected existing Raw keys under exact Task_498 prefix: {len(unexpected)}")
    annotations = [
        ingest_annotation(s3, name, plan["annotations_payload"][name])
        for name in OFFICIAL_ANNOTATIONS
    ]
    scratch_root = Path(tempfile.mkdtemp(prefix="task498-raw-ingest-"))
    try:
        clips = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for index, result in enumerate(
                executor.map(
                    lambda item: ingest_clip(s3, item, scratch_root),
                    plan["clips"],
                ),
                1,
            ):
                clips.append(result)
                if index % 50 == 0 or index == len(plan["clips"]):
                    print(
                        json.dumps(
                            {
                                "event": "raw_ingest_progress",
                                "completed_rgb_clips": index,
                                "total_rgb_clips": len(plan["clips"]),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    finally:
        scratch_root.rmdir()
    stable_clips = [
        {key: item[key] for key in (
            "clip_id",
            "upstream_path",
            "upstream_git_oid",
            "upstream_lfs_oid",
            "key",
            "version_id",
            "bytes",
            "sha256",
        )}
        for item in clips
    ]
    unsigned_manifest = {
        "schema_version": "task498-raw-source-manifest/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source": {
            "dataset": "FineGym v1.1",
            "official_url": OFFICIAL_DATASET_URL,
            "official_annotation_release": "v1.1",
            "official_split": "Gym288 train",
            "mirror_dataset": MIRROR_DATASET,
            "mirror_revision": MIRROR_REVISION,
            "mirror_role": "RGB sub-action transport only",
        },
        "rights": {
            "annotation_license": "CC BY-NC 4.0",
            "video_rights": "retained by original source publishers",
            "commercial_clearance": False,
        },
        "counts": {
            "annotation_objects": len(annotations),
            "rgb_clip_objects": len(stable_clips),
            "eligible_subactions": len(plan["eligible_subactions"]),
            "phase_boundary_candidates": sum(
                item["stage_count"] - 1 for item in plan["eligible_subactions"]
            ),
            "element_labels": len({item["class_label"] for item in plan["eligible_subactions"]}),
            "source_videos": len({item["source_video_id"] for item in plan["eligible_subactions"]}),
            "raw_payload_objects": len(annotations) + len(stable_clips),
            "raw_payload_bytes": plan["payload_bytes"],
            "mirror_rgb_files_observed": plan["mirror_rgb_file_count"],
            "mirror_part_file_counts": plan["mirror_part_file_counts"],
        },
        "selection_rule": (
            "Gym288 v1.1 train rows whose official segment has two or three contiguous "
            "phases and event code 1 (vault); validation rows are excluded"
        ),
        "annotations": annotations,
        "clips": stable_clips,
        "eligible_subactions": plan["eligible_subactions"],
    }
    logical_digest = sha256_bytes(canonical_bytes(unsigned_manifest))
    manifest = {**unsigned_manifest, "manifest_digest_sha256": logical_digest}
    manifest_bytes = canonical_bytes(manifest)
    manifest_sha = sha256_bytes(manifest_bytes)
    manifest_record = _put_create_only(
        s3,
        key=RAW_MANIFEST_KEY,
        body=manifest_bytes,
        size=len(manifest_bytes),
        sha256=manifest_sha,
        content_type="application/json",
        source_kind="raw-source-manifest",
    )
    if manifest_output is not None:
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        with manifest_output.open("xb") as handle:
            handle.write(manifest_bytes)
    after = set(_list_prefix_keys(s3))
    expected_all = expected_payload_keys | {RAW_MANIFEST_KEY}
    if after != expected_all:
        raise ValueError("exact Task_498 Raw prefix does not match the committed source inventory")
    return {
        "status": "PASS",
        "mutation": "create-only",
        "manifest_key": RAW_MANIFEST_KEY,
        "manifest_version_id": manifest_record["version_id"],
        "manifest_digest_sha256": logical_digest,
        "manifest_object_sha256": manifest_sha,
        "raw_payload_objects": len(expected_payload_keys),
        "raw_payload_bytes": plan["payload_bytes"],
        "prefix_object_count": len(after),
        "created_rgb_clip_objects": sum(bool(item.get("created")) for item in clips),
        "reused_rgb_clip_objects": sum(not bool(item.get("created")) for item in clips),
    }


def plan_summary(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "PLANNED",
        "mutation": "none",
        "task": TASK_ID,
        "raw_prefix": f"s3://{RAW_BUCKET}/{RAW_PREFIX}",
        "annotation_objects": EXPECTED_ANNOTATION_OBJECTS,
        "rgb_clip_objects": len(plan["clips"]),
        "raw_payload_bytes": plan["payload_bytes"],
        "eligible_subactions": len(plan["eligible_subactions"]),
        "phase_boundary_candidates": sum(
            item["stage_count"] - 1 for item in plan["eligible_subactions"]
        ),
        "policy": "create-only; no overwrite; no delete",
    }
