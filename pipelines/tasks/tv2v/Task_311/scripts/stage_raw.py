#!/usr/bin/env python3
"""Build Task 311's composite Raw without duplicating Task 309 VidOR videos."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

import boto3
import requests
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError
from remotezip import RemoteZip


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_OFFICIAL_VIDEOS,
    OFFICIAL_FILE_SHA256,
    OFFICIAL_MC_COMMIT,
    OFFICIAL_OE_COMMIT,
    RAW_S3_PREFIX,
    SHARED_VIDEO_RAW_S3_PREFIX,
)
from src.pipeline.source import NExTQASource, sha256_file  # noqa: E402


EXPECTED_ACCOUNT = "__OMNI_AWS_ACCOUNT__"
OWNER_TAG = "task-owner"
NEXVIDEO_FILE_ID = "1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH"
NEXVIDEO_URL = (
    "https://drive.usercontent.google.com/download"
    f"?id={NEXVIDEO_FILE_ID}&export=download&confirm=t"
)
NEXVIDEO_BYTES = 24_253_160_380
NEXVIDEO_FILENAME = "NExTVideo.zip"
NEXVIDEO_LAST_MODIFIED = "Tue, 14 Mar 2023 14:16:03 GMT"
VIDOR_REVISION = "ada7e5ceebdeccea3840c98a41e67bf74804b77e"
VIDOR_BASE_URL = (
    "https://huggingface.co/datasets/shangxd/vidor/resolve/"
    f"{VIDOR_REVISION}/"
)
VIDOR_ARCHIVE_IDENTITY_PATH = (
    TASK_ROOT / "config" / "2026-08-22_vidor-shared-archives.json"
)
VIDOR_ARCHIVE_IDENTITY_SHA256 = (
    "a7e262e9ad45b4546f77c537325334bccee544e5ce5c250c8dc7f991e3e75074"
)
EXPECTED_VIDOR_ARCHIVE_NAMES = (
    "training-video-part1.zip",
    "training-video-part2.zip",
    "training-video-part3.zip",
    "training-video-part4.zip",
    "training-video-part5.zip",
    "training-video-part6.zip",
    "training-video-part7.zip",
    "training-video-part8.zip",
    "validation-video.zip",
)


def load_vidor_archive_identities() -> tuple[tuple[str, int, str], ...]:
    payload = VIDOR_ARCHIVE_IDENTITY_PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest() != VIDOR_ARCHIVE_IDENTITY_SHA256:
        raise ValueError("Frozen VidOR shared-archive identity file differs")
    value = json.loads(payload)
    if (
        value.get("schema") != "task311-shared-vidor-archive-identities/1"
        or value.get("source_task") != "Task_309_video_object_relation_annotation"
        or value.get("repository") != "shangxd/vidor"
        or value.get("revision") != VIDOR_REVISION
        or not isinstance(value.get("archives"), list)
    ):
        raise ValueError("Frozen VidOR shared-archive identity header differs")
    archives: list[tuple[str, int, str]] = []
    for item in value["archives"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "bytes", "sha256"}
            or not isinstance(item["name"], str)
            or not isinstance(item["bytes"], int)
            or item["bytes"] <= 0
            or not isinstance(item["sha256"], str)
            or len(item["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in item["sha256"])
        ):
            raise ValueError("Malformed frozen VidOR shared-archive identity")
        archives.append((item["name"], item["bytes"], item["sha256"]))
    if tuple(item[0] for item in archives) != EXPECTED_VIDOR_ARCHIVE_NAMES:
        raise ValueError("Frozen VidOR shared-archive name/order differs")
    return tuple(archives)


VIDOR_VIDEO_ARCHIVES = load_vidor_archive_identities()
EXPECTED_SHARED_VIDEOS = 3_821
EXPECTED_SHARED_VIDEO_BYTES = 17_982_383_680
EXPECTED_SUPPLEMENT_VIDEOS = 1_619
EXPECTED_SUPPLEMENT_VIDEO_BYTES = 6_600_846_289
RAW_MANIFEST_KEY = "_RAW_MANIFEST.json"
SHARING_KEY = "_SHARED_RAW_DECLARATION.json"
SOURCE_REGISTRY_KEY = "_SOURCE_REGISTRY.json"
SOURCE_INDEX_KEY = "_SOURCE_ARCHIVE_INDEX.json"
DOWNLOAD_CHUNK_BYTES = 64 * 1024 * 1024
DOWNLOAD_RETRIES = 8
DOWNLOAD_CONNECT_TIMEOUT_SECONDS = 30
DOWNLOAD_READ_TIMEOUT_SECONDS = 300
RAW_CHECKPOINT_SCHEMA = "task311-composite-raw-checkpoint/2"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"


def sha256_stream(stream: BinaryIO) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        size += len(chunk)
        digest.update(chunk)
    return size, digest.hexdigest()


def download_exact_ranges(
    url: str,
    destination: Path,
    *,
    expected_bytes: int,
    chunk_bytes: int = DOWNLOAD_CHUNK_BYTES,
    retries: int = DOWNLOAD_RETRIES,
) -> None:
    """Resume a download only from exact, validated HTTP byte ranges.

    Each response is first written to a temporary chunk. Nothing is appended to
    the durable cache until status, Content-Range, Content-Length (when present),
    and the received byte count all agree with the requested range.
    """

    if expected_bytes <= 0:
        raise ValueError("Expected download size must be positive")
    if chunk_bytes <= 0:
        raise ValueError("Download chunk size must be positive")
    if retries <= 0:
        raise ValueError("Download retry count must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not destination.is_file():
        raise FileExistsError(f"Download cache is not a regular file: {destination}")
    current_bytes = destination.stat().st_size if destination.exists() else 0
    if current_bytes > expected_bytes:
        raise FileExistsError(
            f"Download cache exceeds frozen size: {destination} "
            f"({current_bytes} > {expected_bytes})"
        )

    while current_bytes < expected_bytes:
        range_end = min(current_bytes + chunk_bytes, expected_bytes) - 1
        expected_range_bytes = range_end - current_bytes + 1
        expected_content_range = (
            f"bytes {current_bytes}-{range_end}/{expected_bytes}"
        )
        temporary = destination.with_name(
            f".{destination.name}.{current_bytes}-{range_end}.part"
        )
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            temporary.unlink(missing_ok=True)
            response: requests.Response | None = None
            try:
                response = requests.get(
                    url,
                    headers={
                        "Accept-Encoding": "identity",
                        "Range": f"bytes={current_bytes}-{range_end}",
                    },
                    stream=True,
                    allow_redirects=True,
                    timeout=(
                        DOWNLOAD_CONNECT_TIMEOUT_SECONDS,
                        DOWNLOAD_READ_TIMEOUT_SECONDS,
                    ),
                )
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(
                        "Range request was not honored: "
                        f"status={response.status_code}, url={url}"
                    )
                content_range = response.headers.get("Content-Range")
                if content_range != expected_content_range:
                    raise ValueError(
                        "Content-Range differs: "
                        f"expected={expected_content_range!r}, "
                        f"actual={content_range!r}"
                    )
                content_length = response.headers.get("Content-Length")
                if (
                    content_length is not None
                    and int(content_length) != expected_range_bytes
                ):
                    raise ValueError(
                        "Range Content-Length differs: "
                        f"expected={expected_range_bytes}, actual={content_length}"
                    )
                received = 0
                with temporary.open("xb") as target:
                    for payload in response.iter_content(chunk_size=8 * 1024 * 1024):
                        if not payload:
                            continue
                        received += len(payload)
                        if received > expected_range_bytes:
                            raise ValueError("Range response exceeded requested bytes")
                        target.write(payload)
                    target.flush()
                    os.fsync(target.fileno())
                if received != expected_range_bytes:
                    raise ValueError(
                        "Range response byte count differs: "
                        f"expected={expected_range_bytes}, actual={received}"
                    )
                if destination.exists() and destination.stat().st_size != current_bytes:
                    raise RuntimeError(
                        f"Download cache changed concurrently: {destination}"
                    )
                with destination.open("ab") as target, temporary.open("rb") as source:
                    for payload in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        target.write(payload)
                    target.flush()
                    os.fsync(target.fileno())
                temporary.unlink()
                if destination.stat().st_size != range_end + 1:
                    raise RuntimeError(
                        f"Download cache append differs: {destination}"
                    )
                current_bytes = range_end + 1
                print(
                    f"DOWNLOAD_RANGE_PASS\t{destination.name}\t"
                    f"{current_bytes}/{expected_bytes}",
                    flush=True,
                )
                break
            except (OSError, ValueError, RuntimeError, requests.RequestException) as error:
                last_error = error
                temporary.unlink(missing_ok=True)
                if attempt == retries:
                    raise RuntimeError(
                        f"Exact range download failed after {retries} attempts: "
                        f"{destination}, range={current_bytes}-{range_end}; "
                        f"last_error={type(last_error).__name__}: {last_error}"
                    ) from last_error
                time.sleep(min(attempt * 3, 15))
            finally:
                if response is not None:
                    response.close()


class S3RangeReader(io.RawIOBase):
    """Seekable exact-VersionId S3 reader that never creates a signed URL."""

    def __init__(
        self,
        s3: Any,
        *,
        bucket: str,
        key: str,
        version_id: str,
        size: int,
    ) -> None:
        super().__init__()
        self.s3 = s3
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        self.size = size
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self.position + offset
        elif whence == os.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"Unsupported seek mode: {whence}")
        if position < 0:
            raise ValueError("Negative S3 seek")
        self.position = min(position, self.size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size or size == 0:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.position + size - 1)
        response = self.s3.get_object(
            Bucket=self.bucket,
            Key=self.key,
            VersionId=self.version_id,
            Range=f"bytes={self.position}-{end}",
        )
        try:
            payload = response["Body"].read()
        finally:
            response["Body"].close()
        expected = end - self.position + 1
        if len(payload) != expected:
            raise OSError(
                f"Short S3 range read for s3://{self.bucket}/{self.key}@{self.version_id}"
            )
        self.position = end + 1
        return payload


def write_json_atomic(path: Path, value: Any) -> None:
    payload = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(payload)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json_same_or_fail(path: Path, value: Any) -> None:
    payload = json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different JSON: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def stable_object_record(record: dict[str, Any]) -> dict[str, Any]:
    """Remove the transient create/skip result from a verified object record."""

    return {key: value for key, value in record.items() if key != "status"}


def raw_shared_archive_bindings(
    shared_records: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "archive_name": name,
            "key": shared_records[name]["key"],
            "version_id": shared_records[name]["version_id"],
            "bytes": shared_records[name]["bytes"],
            "sha256": shared_records[name]["sha256"],
        }
        for name, _, _ in VIDOR_VIDEO_ARCHIVES
    ]


def seal_raw_checkpoint(
    *,
    plan: dict[str, Any],
    intake_commit: str,
    shared_archive_bindings: list[dict[str, Any]],
    video_records: list[dict[str, Any]],
    task_objects: list[dict[str, Any]],
) -> dict[str, Any]:
    checkpoint: dict[str, Any] = {
        "schema": RAW_CHECKPOINT_SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "archive_index_sha256": plan["archive_index_sha256"],
        "raw_intake_commit": intake_commit,
        "total_video_count": len(plan["entries"]),
        "completed_video_count": len(video_records),
        "shared_archive_bindings": shared_archive_bindings,
        "video_records": video_records,
        "task_objects": task_objects,
    }
    checkpoint["checkpoint_sha256"] = hashlib.sha256(
        canonical_bytes(checkpoint)
    ).hexdigest()
    return checkpoint


def load_raw_checkpoint(
    path: Path,
    *,
    plan: dict[str, Any],
    intake_commit: str,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = {
        "schema",
        "plan_sha256",
        "archive_index_sha256",
        "raw_intake_commit",
        "total_video_count",
        "completed_video_count",
        "shared_archive_bindings",
        "video_records",
        "task_objects",
        "checkpoint_sha256",
    }
    if not isinstance(checkpoint, dict) or set(checkpoint) != expected_keys:
        raise ValueError("Raw checkpoint shape differs")
    supplied_digest = checkpoint["checkpoint_sha256"]
    unsealed = {
        key: value
        for key, value in checkpoint.items()
        if key != "checkpoint_sha256"
    }
    actual_digest = hashlib.sha256(canonical_bytes(unsealed)).hexdigest()
    if supplied_digest != actual_digest:
        raise ValueError("Raw checkpoint digest differs")
    if (
        checkpoint["schema"] != RAW_CHECKPOINT_SCHEMA
        or checkpoint["plan_sha256"] != plan["plan_sha256"]
        or checkpoint["archive_index_sha256"] != plan["archive_index_sha256"]
        or checkpoint["raw_intake_commit"] != intake_commit
        or checkpoint["total_video_count"] != len(plan["entries"])
    ):
        raise ValueError("Raw checkpoint execution identity differs")
    completed = checkpoint["completed_video_count"]
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or completed <= 0
        or completed > len(plan["entries"])
        or (completed % 10 != 0 and completed != len(plan["entries"]))
        or not isinstance(checkpoint["video_records"], list)
        or len(checkpoint["video_records"]) != completed
        or not all(isinstance(item, dict) for item in checkpoint["video_records"])
        or not isinstance(checkpoint["task_objects"], list)
        or not all(isinstance(item, dict) for item in checkpoint["task_objects"])
        or not isinstance(checkpoint["shared_archive_bindings"], list)
        or not all(
            isinstance(item, dict)
            for item in checkpoint["shared_archive_bindings"]
        )
    ):
        raise ValueError("Raw checkpoint progress is malformed")
    return checkpoint


def parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError("Raw prefix must be a non-root s3:// URI")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError("Raw prefix must not contain credentials, query, or fragment")
    return parsed.netloc, parsed.path.strip("/") + "/"


def git_head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def verify_repo(path: Path, expected_commit: str) -> None:
    if git_head(path) != expected_commit:
        raise ValueError(f"Official repository commit mismatch: {path}")
    dirty = subprocess.run(
        ["git", "-C", str(path), "status", "--porcelain=v1"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    if dirty:
        raise ValueError(f"Official repository checkout is dirty: {path}")


def clean_git_head(path: Path) -> str:
    head = git_head(path)
    dirty = subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    if dirty:
        raise ValueError(f"Raw intake repository checkout is dirty: {path}")
    return head


def source_layout(work_dir: Path, oe_repo: Path, qa_repo: Path) -> Path:
    root = work_dir / "source-layout"
    for directory in (
        root / "annotations" / "NExT-OE",
        root / "annotations" / "NExT-QA",
        root / "NExTVideo",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    links = {
        root / "annotations" / "NExT-OE" / f"{split}.csv": (
            oe_repo / "dataset" / "nextqa" / f"{split}.csv"
        )
        for split in ("train", "val", "test")
    }
    links[root / "annotations" / "NExT-QA" / "map_vid_vidorID.json"] = (
        qa_repo / "dataset" / "nextqa" / "map_vid_vidorID.json"
    )
    for link, target in links.items():
        if link.exists() or link.is_symlink():
            if link.resolve() != target.resolve():
                raise FileExistsError(f"Source-layout link differs: {link}")
        else:
            link.symlink_to(target.resolve())
    return root


def nexvideo_headers() -> dict[str, Any]:
    response = requests.get(
        NEXVIDEO_URL,
        headers={"Range": "bytes=0-0"},
        timeout=60,
        allow_redirects=True,
        stream=True,
    )
    try:
        response.raise_for_status()
        if response.status_code != 206:
            raise ValueError("Official NExTVideo did not honor Range")
        content_range = response.headers.get("content-range", "")
        if content_range != f"bytes 0-0/{NEXVIDEO_BYTES}":
            raise ValueError(f"Official NExTVideo length changed: {content_range}")
        disposition = response.headers.get("content-disposition", "")
        if f'filename="{NEXVIDEO_FILENAME}"' not in disposition:
            raise ValueError(f"Official NExTVideo filename changed: {disposition}")
        last_modified = response.headers.get("last-modified")
        if last_modified != NEXVIDEO_LAST_MODIFIED:
            raise ValueError(f"Official NExTVideo Last-Modified changed: {last_modified}")
        if len(response.raw.read(2)) != 1:
            raise ValueError("Official NExTVideo Range body is not one byte")
        return {
            "publisher_url": "https://doc-doc.github.io/docs/nextqa.html",
            "google_drive_file_id": NEXVIDEO_FILE_ID,
            "filename": NEXVIDEO_FILENAME,
            "bytes": NEXVIDEO_BYTES,
            "last_modified": last_modified,
            "accept_ranges": response.headers.get("accept-ranges"),
        }
    finally:
        response.close()


def build_plan(dataset_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = NExTQASource(
        dataset_root,
        require_official_counts=True,
        require_media=False,
    )
    source_report = source.inventory_report()
    annotations = source._read_rows()
    mapping = source._load_map()
    annotated_video_ids = {row.video_id for row in annotations}
    if len(annotated_video_ids) != EXPECTED_OFFICIAL_VIDEOS:
        raise ValueError("Official annotated-video census changed")
    expected_members = {
        f"NExTVideo/{mapping[video_id]}.mp4" for video_id in annotated_video_ids
    }

    headers = nexvideo_headers()
    with RemoteZip(NEXVIDEO_URL) as archive:
        all_infos = archive.infolist()
        next_infos = {
            info.filename: info
            for info in all_infos
            if not info.is_dir() and info.filename.endswith(".mp4")
        }
    if set(next_infos) != expected_members:
        missing = sorted(expected_members - set(next_infos))
        unexpected = sorted(set(next_infos) - expected_members)
        raise ValueError(
            f"NExTVideo/map mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    shared_infos: dict[str, dict[str, Any]] = {}
    shared_archive_counts: dict[str, int] = {}
    for archive_name, archive_bytes, archive_sha256 in VIDOR_VIDEO_ARCHIVES:
        url = VIDOR_BASE_URL + urllib.parse.quote(archive_name) + "?download=true"
        with RemoteZip(url) as archive:
            infos = tuple(
                info
                for info in archive.infolist()
                if not info.is_dir() and info.filename.endswith(".mp4")
            )
        shared_archive_counts[archive_name] = len(infos)
        for info in infos:
            if not info.filename.startswith("video/"):
                raise ValueError(f"Unexpected VidOR member root: {info.filename}")
            relative = info.filename.removeprefix("video/")
            if relative in shared_infos:
                raise ValueError(f"Duplicate VidOR member path: {relative}")
            shared_infos[relative] = {
                "archive_name": archive_name,
                "archive_bytes": archive_bytes,
                "archive_sha256": archive_sha256,
                "member": info.filename,
                "bytes": info.file_size,
                "crc32": f"{info.CRC:08x}",
                "compressed_bytes": info.compress_size,
            }
    if len(shared_infos) != 7_835:
        raise ValueError(f"Task 309 VidOR video census changed: {len(shared_infos)}")

    entries: list[dict[str, Any]] = []
    for member, info in sorted(next_infos.items()):
        relative = member.removeprefix("NExTVideo/")
        shared = shared_infos.get(relative)
        common = {
            "logical_member": member,
            "vidor_relative_id": relative.removesuffix(".mp4"),
            "bytes": info.file_size,
            "nextvideo_crc32": f"{info.CRC:08x}",
            "nextvideo_compressed_bytes": info.compress_size,
        }
        if shared is not None:
            if (
                shared["bytes"] != info.file_size
                or shared["crc32"] != f"{info.CRC:08x}"
            ):
                raise ValueError(f"NExTVideo/VidOR member differs: {relative}")
            entries.append(
                {
                    **common,
                    "backend": "task309_shared_zip_member",
                    "shared_archive_name": shared["archive_name"],
                    "shared_member": shared["member"],
                }
            )
        else:
            entries.append(
                {
                    **common,
                    "backend": "task311_supplement_object",
                    "supplement_key": member,
                }
            )

    shared_entries = [item for item in entries if item["backend"].startswith("task309")]
    supplement_entries = [item for item in entries if item["backend"].startswith("task311")]
    measured = (
        len(shared_entries),
        sum(item["bytes"] for item in shared_entries),
        len(supplement_entries),
        sum(item["bytes"] for item in supplement_entries),
    )
    expected = (
        EXPECTED_SHARED_VIDEOS,
        EXPECTED_SHARED_VIDEO_BYTES,
        EXPECTED_SUPPLEMENT_VIDEOS,
        EXPECTED_SUPPLEMENT_VIDEO_BYTES,
    )
    if measured != expected:
        raise ValueError(f"Frozen shared/supplement census changed: {measured} != {expected}")

    plan: dict[str, Any] = {
        "schema": "task311-composite-raw-plan/1",
        "task_raw_prefix": RAW_S3_PREFIX + "/",
        "shared_video_raw_prefix": SHARED_VIDEO_RAW_S3_PREFIX + "/",
        "nextvideo_archive": headers,
        "nextvideo_archive_member_count": len(all_infos),
        "nextvideo_video_count": len(entries),
        "nextvideo_video_bytes": sum(item["bytes"] for item in entries),
        "shared_video_count": len(shared_entries),
        "shared_video_bytes": sum(item["bytes"] for item in shared_entries),
        "supplement_video_count": len(supplement_entries),
        "supplement_video_bytes": sum(item["bytes"] for item in supplement_entries),
        "task309_distribution": {
            "repository": "shangxd/vidor",
            "revision": VIDOR_REVISION,
            "archive_member_counts": shared_archive_counts,
            "archives": [
                {"name": name, "bytes": size, "sha256": digest}
                for name, size, digest in VIDOR_VIDEO_ARCHIVES
            ],
        },
        "source_inventory_sha256": source_report["inventory_sha256"],
        "selection_sha256": source_report["selection_sha256"],
        "entries": entries,
    }
    plan["archive_index_sha256"] = hashlib.sha256(
        canonical_bytes(entries)
    ).hexdigest()
    plan["plan_sha256"] = hashlib.sha256(canonical_bytes(plan)).hexdigest()
    return plan, next_infos


def task_object_tags() -> str:
    return urllib.parse.urlencode(
        {"Owner": OWNER_TAG, "Task": "Task_311", "Stage": "Raw"}
    )


def shared_object_tags() -> str:
    return urllib.parse.urlencode(
        {
            "Owner": OWNER_TAG,
            "Task": "Task_309",
            "Stage": "Raw",
        }
    )


def current_version(s3: Any, bucket: str, key: str) -> dict[str, Any] | None:
    response = s3.list_object_versions(Bucket=bucket, Prefix=key)
    versions = [item for item in response.get("Versions", []) if item["Key"] == key]
    markers = [item for item in response.get("DeleteMarkers", []) if item["Key"] == key]
    if markers:
        raise ValueError(f"Raw key has delete-marker history: {key}")
    if len(versions) > 1:
        raise ValueError(f"Raw create-once key has multiple versions: {key}")
    latest = [item for item in versions if item.get("IsLatest")]
    if not latest:
        return None
    if len(latest) != 1:
        raise ValueError(f"Raw key lacks one current version: {key}")
    return latest[0]


def readback_object(
    s3: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_bytes: int,
    expected_sha256: str,
    expected_task: str,
) -> dict[str, Any]:
    head = s3.head_object(Bucket=bucket, Key=key, VersionId=version_id)
    if head["ContentLength"] != expected_bytes:
        raise ValueError(f"S3 byte count differs: s3://{bucket}/{key}@{version_id}")
    if head.get("Metadata", {}).get("sha256") != expected_sha256:
        raise ValueError(f"S3 SHA metadata differs: s3://{bucket}/{key}@{version_id}")
    if head.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"S3 encryption differs: s3://{bucket}/{key}@{version_id}")
    tags_response = s3.get_object_tagging(Bucket=bucket, Key=key, VersionId=version_id)
    tags = {item["Key"]: item["Value"] for item in tags_response.get("TagSet", [])}
    if tags.get("Owner") != OWNER_TAG or tags.get("Task") != expected_task:
        raise ValueError(f"S3 ownership tags differ: s3://{bucket}/{key}@{version_id}")
    response = s3.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    size, digest = sha256_stream(response["Body"])
    response["Body"].close()
    if size != expected_bytes or digest != expected_sha256:
        raise ValueError(f"S3 full readback differs: s3://{bucket}/{key}@{version_id}")
    return {
        "s3_uri": f"s3://{bucket}/{key}",
        "key": key,
        "version_id": version_id,
        "bytes": expected_bytes,
        "sha256": expected_sha256,
        "server_side_encryption": "AES256",
        "tags": tags,
        "full_readback_status": "PASS",
    }


def verify_shared_archives(
    s3: Any,
    *,
    bucket: str,
    shared_prefix: str,
    work_dir: Path,
    bootstrap_missing: bool,
    intake_commit: str,
    archive_specs: tuple[tuple[str, int, str], ...] = VIDOR_VIDEO_ARCHIVES,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, size, digest in archive_specs:
        key = shared_prefix + name
        version = current_version(s3, bucket, key)
        if version is None:
            if not bootstrap_missing:
                raise FileNotFoundError(
                    f"Task 309 shared Raw is not complete yet: s3://{bucket}/{key}; "
                    "rerun with --bootstrap-missing-shared only under the explicit "
                    "Task 311 shared-Raw authorization"
                )
            cache = work_dir / "shared-archive-cache" / name
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                if not cache.is_file() or cache.stat().st_size > size:
                    raise FileExistsError(f"Shared archive cache is invalid: {cache}")
                if cache.stat().st_size == size and sha256_file(cache) != digest:
                    raise FileExistsError(
                        f"Complete-sized shared archive cache differs: {cache}"
                    )
            url = VIDOR_BASE_URL + urllib.parse.quote(name) + "?download=true"
            download_exact_ranges(
                url,
                cache,
                expected_bytes=size,
            )
            if cache.stat().st_size != size or sha256_file(cache) != digest:
                raise ValueError(f"Downloaded shared archive differs: {name}")
            with cache.open("rb") as source:
                try:
                    response = s3.put_object(
                        Bucket=bucket,
                        Key=key,
                        Body=source,
                        ContentLength=size,
                        ContentType="application/zip",
                        Metadata={
                            "sha256": digest,
                            "upstream-revision": VIDOR_REVISION,
                            "shared-raw-builder": "Task_311",
                            "shared-raw-builder-commit": intake_commit,
                        },
                        ChecksumSHA256=base64.b64encode(
                            bytes.fromhex(digest)
                        ).decode("ascii"),
                        ServerSideEncryption="AES256",
                        Tagging=shared_object_tags(),
                        IfNoneMatch="*",
                    )
                except ClientError as error:
                    if (
                        error.response.get("ResponseMetadata", {}).get(
                            "HTTPStatusCode"
                        )
                        == 412
                    ):
                        raise ValueError(
                            f"Shared Raw create-only race detected: s3://{bucket}/{key}"
                        ) from error
                    raise
            version_id = response.get("VersionId")
            if not version_id:
                raise ValueError(f"Shared Raw upload returned no VersionId: {key}")
            version = {"VersionId": version_id}
            created_by = "Task_311"
        else:
            created_by = "existing_Task_309_Raw"
        record = readback_object(
            s3,
            bucket=bucket,
            key=key,
            version_id=version["VersionId"],
            expected_bytes=size,
            expected_sha256=digest,
            expected_task="Task_309",
        )
        record["archive_name"] = name
        record["upstream_revision"] = VIDOR_REVISION
        record["shared_raw_builder"] = created_by
        result[name] = record
        print(f"SHARED_ARCHIVE_PASS\t{name}\t{version['VersionId']}", flush=True)
        cache = work_dir / "shared-archive-cache" / name
        if created_by == "Task_311":
            cache.unlink(missing_ok=True)
    return result


def verify_task_prefix(
    s3: Any,
    *,
    bucket: str,
    prefix: str,
    allowed_keys: set[str],
) -> None:
    version_pages = s3.get_paginator("list_object_versions").paginate(
        Bucket=bucket,
        Prefix=prefix,
    )
    versions: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    for page in version_pages:
        versions.extend(page.get("Versions", []))
        markers.extend(page.get("DeleteMarkers", []))
    unexpected = sorted(
        item["Key"]
        for item in versions
        if item["Key"] not in allowed_keys
    )
    upload_pages = s3.get_paginator("list_multipart_uploads").paginate(
        Bucket=bucket,
        Prefix=prefix,
    )
    uploads = [item for page in upload_pages for item in page.get("Uploads", [])]
    if unexpected or markers or uploads:
        raise ValueError(
            "Task 311 Raw prefix has unexpected state: "
            f"unexpected={unexpected[:5]}, delete_markers={len(markers)}, "
            f"multipart_uploads={len(uploads)}"
        )


def put_bytes_create_only(
    s3: Any,
    *,
    bucket: str,
    key: str,
    payload: bytes,
    content_type: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    digest = hashlib.sha256(payload).hexdigest()
    version = current_version(s3, bucket, key)
    if version is None:
        response = s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=payload,
            ContentLength=len(payload),
            ContentType=content_type,
            Metadata={**metadata, "sha256": digest},
            ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
            ServerSideEncryption="AES256",
            Tagging=task_object_tags(),
            IfNoneMatch="*",
        )
        version_id = response.get("VersionId")
        status = "CREATED"
    else:
        version_id = version["VersionId"]
        status = "SKIPPED_EXACT"
    if not version_id:
        raise ValueError(f"VersionId missing for s3://{bucket}/{key}")
    record = readback_object(
        s3,
        bucket=bucket,
        key=key,
        version_id=version_id,
        expected_bytes=len(payload),
        expected_sha256=digest,
        expected_task="Task_311",
    )
    record["status"] = status
    return record


def put_file_create_only(
    s3: Any,
    *,
    bucket: str,
    key: str,
    path: Path,
    expected_crc32: str,
) -> dict[str, Any]:
    size = path.stat().st_size
    digest = sha256_file(path)
    version = current_version(s3, bucket, key)
    if version is None:
        with path.open("rb") as source:
            response = s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=source,
                ContentLength=size,
                ContentType="video/mp4",
                Metadata={
                    "sha256": digest,
                    "source-archive-crc32": expected_crc32,
                    "source-google-drive-file-id": NEXVIDEO_FILE_ID,
                },
                ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
                ServerSideEncryption="AES256",
                Tagging=task_object_tags(),
                IfNoneMatch="*",
            )
        version_id = response.get("VersionId")
        status = "CREATED"
    else:
        version_id = version["VersionId"]
        status = "SKIPPED_EXACT"
    if not version_id:
        raise ValueError(f"VersionId missing for s3://{bucket}/{key}")
    record = readback_object(
        s3,
        bucket=bucket,
        key=key,
        version_id=version_id,
        expected_bytes=size,
        expected_sha256=digest,
        expected_task="Task_311",
    )
    record["status"] = status
    record["source_archive_crc32"] = expected_crc32
    return record


def annotation_payloads(oe_repo: Path, qa_repo: Path) -> list[tuple[str, bytes, str]]:
    rows: list[tuple[str, bytes, str]] = []
    for split in ("train", "val", "test"):
        key = f"annotations/NExT-OE/{split}.csv"
        payload = (oe_repo / "dataset" / "nextqa" / f"{split}.csv").read_bytes()
        if hashlib.sha256(payload).hexdigest() != OFFICIAL_FILE_SHA256[key]:
            raise ValueError(f"Official annotation digest changed: {key}")
        rows.append((key, payload, "text/csv"))
    key = "annotations/NExT-QA/map_vid_vidorID.json"
    payload = (qa_repo / "dataset" / "nextqa" / "map_vid_vidorID.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != OFFICIAL_FILE_SHA256[key]:
        raise ValueError(f"Official map digest changed: {key}")
    rows.append((key, payload, "application/json"))
    for repository_name, repository, commit in (
        ("NExT-OE", oe_repo, OFFICIAL_OE_COMMIT),
        ("NExT-QA", qa_repo, OFFICIAL_MC_COMMIT),
    ):
        for name in ("LICENSE", "README.md"):
            rows.append(
                (
                    f"annotations/{repository_name}/{name}",
                    (repository / name).read_bytes(),
                    "text/plain",
                )
            )
        rows.append(
            (
                f"annotations/{repository_name}/_GIT_COMMIT.txt",
                commit.encode("utf-8"),
                "text/plain",
            )
        )
    return rows


def hash_member(archive: Any, info: Any) -> tuple[int, str]:
    with archive.open(info, "r") as source:
        return sha256_stream(source)


def materialize_member(
    archive: Any,
    info: Any,
    destination: Path,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with archive.open(info, "r") as source, destination.open("xb") as target:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            target.write(chunk)
            size += len(chunk)
            digest.update(chunk)
        target.flush()
        os.fsync(target.fileno())
    return size, digest.hexdigest()


def is_lower_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_resumed_checkpoint(
    s3: Any,
    *,
    bucket: str,
    task_prefix: str,
    plan: dict[str, Any],
    checkpoint: dict[str, Any],
    base_task_objects: list[dict[str, Any]],
    shared_records: dict[str, dict[str, Any]],
    shared_archive_bindings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate every persisted binding before skipping completed Raw work."""

    if checkpoint["shared_archive_bindings"] != shared_archive_bindings:
        raise ValueError("Raw checkpoint shared-archive bindings differ")
    checkpoint_objects = checkpoint["task_objects"]
    if checkpoint_objects[: len(base_task_objects)] != base_task_objects:
        raise ValueError("Raw checkpoint authority-object bindings differ")

    video_records = checkpoint["video_records"]
    completed = checkpoint["completed_video_count"]
    supplement_objects = checkpoint_objects[len(base_task_objects) :]
    expected_supplement_count = sum(
        entry["backend"] == "task311_supplement_object"
        for entry in plan["entries"][:completed]
    )
    if len(supplement_objects) != expected_supplement_count:
        raise ValueError("Raw checkpoint supplement-object count differs")

    supplement_index = 0
    for entry, video_record in zip(plan["entries"][:completed], video_records):
        common = {
            "logical_member": entry["logical_member"],
            "vidor_relative_id": entry["vidor_relative_id"],
            "backend": entry["backend"],
            "bytes": entry["bytes"],
            "crc32": entry["nextvideo_crc32"],
        }
        if entry["backend"] == "task309_shared_zip_member":
            archive = shared_records[entry["shared_archive_name"]]
            digest = video_record.get("sha256")
            if not is_lower_sha256(digest):
                raise ValueError("Raw checkpoint shared-member digest is malformed")
            expected_video_record = {
                **common,
                "sha256": digest,
                "uri": archive["s3_uri"],
                "version_id": archive["version_id"],
                "archive_key": archive["key"],
                "archive_sha256": archive["sha256"],
                "archive_member": entry["shared_member"],
                "cross_distribution_sha256_status": "PASS",
            }
        elif entry["backend"] == "task311_supplement_object":
            object_record = supplement_objects[supplement_index]
            supplement_index += 1
            expected_key = task_prefix + entry["supplement_key"]
            expected_object_keys = {
                "s3_uri",
                "key",
                "version_id",
                "bytes",
                "sha256",
                "server_side_encryption",
                "tags",
                "full_readback_status",
                "source_archive_crc32",
            }
            if (
                set(object_record) != expected_object_keys
                or object_record.get("key") != expected_key
                or object_record.get("s3_uri") != f"s3://{bucket}/{expected_key}"
                or object_record.get("bytes") != entry["bytes"]
                or object_record.get("source_archive_crc32")
                != entry["nextvideo_crc32"]
                or not is_lower_sha256(object_record.get("sha256"))
                or not isinstance(object_record.get("version_id"), str)
                or not object_record["version_id"]
            ):
                raise ValueError("Raw checkpoint supplement-object binding differs")
            verified_object = readback_object(
                s3,
                bucket=bucket,
                key=expected_key,
                version_id=object_record["version_id"],
                expected_bytes=entry["bytes"],
                expected_sha256=object_record["sha256"],
                expected_task="Task_311",
            )
            verified_object["source_archive_crc32"] = entry["nextvideo_crc32"]
            if verified_object != object_record:
                raise ValueError("Raw checkpoint supplement-object readback differs")
            expected_video_record = {
                **common,
                "sha256": object_record["sha256"],
                "uri": object_record["s3_uri"],
                "version_id": object_record["version_id"],
                "object_key": object_record["key"],
                "full_readback_status": object_record["full_readback_status"],
            }
        else:
            raise ValueError("Raw checkpoint contains an unknown backend")
        if video_record != expected_video_record:
            raise ValueError(
                "Raw checkpoint video binding differs: "
                f"{entry['logical_member']}"
            )

    return (
        [dict(item) for item in video_records],
        [dict(item) for item in checkpoint_objects],
    )


def run_apply(
    *,
    plan: dict[str, Any],
    next_infos: dict[str, Any],
    oe_repo: Path,
    qa_repo: Path,
    work_dir: Path,
    inventory_path: Path,
    checkpoint_path: Path,
    profile: str | None,
    region: str,
    bootstrap_missing_shared: bool,
    intake_commit: str,
) -> dict[str, Any]:
    task_bucket, task_prefix = parse_s3_prefix(RAW_S3_PREFIX)
    shared_bucket, shared_prefix = parse_s3_prefix(SHARED_VIDEO_RAW_S3_PREFIX)
    if task_bucket != shared_bucket:
        raise ValueError("Composite Raw prefixes must use one bucket")
    session = boto3.Session(profile_name=profile, region_name=region)
    sts = session.client("sts", region_name=region)
    if sts.get_caller_identity()["Account"] != EXPECTED_ACCOUNT:
        raise ValueError("AWS account differs from frozen Task 311 destination")
    s3 = session.client(
        "s3",
        region_name=region,
        config=BotocoreConfig(
            signature_version="s3v4",
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )
    location = s3.get_bucket_location(Bucket=task_bucket).get("LocationConstraint") or "us-east-1"
    if location != region:
        raise ValueError(f"Bucket region {location} != requested region {region}")
    versioning = s3.get_bucket_versioning(Bucket=task_bucket).get("Status")
    if versioning != "Enabled":
        raise ValueError("Raw bucket versioning must be Enabled")

    annotation_rows = annotation_payloads(oe_repo, qa_repo)
    supplement_keys = {
        task_prefix + item["supplement_key"]
        for item in plan["entries"]
        if item["backend"] == "task311_supplement_object"
    }
    control_keys = {
        task_prefix + key
        for key in (RAW_MANIFEST_KEY, SHARING_KEY, SOURCE_REGISTRY_KEY, SOURCE_INDEX_KEY)
    }
    annotation_keys = {task_prefix + item[0] for item in annotation_rows}
    verify_task_prefix(
        s3,
        bucket=task_bucket,
        prefix=task_prefix,
        allowed_keys=supplement_keys | control_keys | annotation_keys,
    )
    checkpoint = load_raw_checkpoint(
        checkpoint_path,
        plan=plan,
        intake_commit=intake_commit,
    )
    shared_records = verify_shared_archives(
        s3,
        bucket=shared_bucket,
        shared_prefix=shared_prefix,
        work_dir=work_dir,
        bootstrap_missing=bootstrap_missing_shared and checkpoint is None,
        intake_commit=intake_commit,
    )
    shared_archive_bindings = raw_shared_archive_bindings(shared_records)
    if (
        checkpoint is not None
        and checkpoint["shared_archive_bindings"] != shared_archive_bindings
    ):
        raise ValueError("Raw checkpoint shared-archive bindings differ")

    task_objects: list[dict[str, Any]] = []
    for key, payload, content_type in annotation_rows:
        record = put_bytes_create_only(
            s3,
            bucket=task_bucket,
            key=task_prefix + key,
            payload=payload,
            content_type=content_type,
            metadata={"source": "official-github"},
        )
        task_objects.append(stable_object_record(record))

    source_index = {
        "schema": "task311-nextvideo-source-index/1",
        "raw_intake_commit": intake_commit,
        "plan_sha256": plan["plan_sha256"],
        "archive_index_sha256": plan["archive_index_sha256"],
        "nextvideo_archive": plan["nextvideo_archive"],
        "task309_distribution": plan["task309_distribution"],
        "video_count": plan["nextvideo_video_count"],
        "shared_video_count": plan["shared_video_count"],
        "supplement_video_count": plan["supplement_video_count"],
        "entries": plan["entries"],
    }
    task_objects.append(
        stable_object_record(
            put_bytes_create_only(
                s3,
                bucket=task_bucket,
                key=task_prefix + SOURCE_INDEX_KEY,
                payload=json_bytes(source_index),
                content_type="application/json",
                metadata={"schema": source_index["schema"]},
            )
        )
    )

    video_records: list[dict[str, Any]] = []
    completed_video_count = 0
    if checkpoint is not None:
        video_records, task_objects = validate_resumed_checkpoint(
            s3,
            bucket=task_bucket,
            task_prefix=task_prefix,
            plan=plan,
            checkpoint=checkpoint,
            base_task_objects=task_objects,
            shared_records=shared_records,
            shared_archive_bindings=shared_archive_bindings,
        )
        completed_video_count = checkpoint["completed_video_count"]
        print(
            f"RAW_CHECKPOINT_RESUME_PASS\t"
            f"{completed_video_count}/{len(plan['entries'])}\t"
            f"{checkpoint['checkpoint_sha256']}",
            flush=True,
        )

    with ExitStack() as stack:
        next_archive = stack.enter_context(RemoteZip(NEXVIDEO_URL))
        shared_archives = {
            name: stack.enter_context(
                zipfile.ZipFile(
                    S3RangeReader(
                        s3,
                        bucket=shared_bucket,
                        key=shared_prefix + name,
                        version_id=shared_records[name]["version_id"],
                        size=size,
                    )
                )
            )
            for name, size, _ in VIDOR_VIDEO_ARCHIVES
        }
        shared_info_maps = {
            name: {info.filename: info for info in archive.infolist()}
            for name, archive in shared_archives.items()
        }
        for index, entry in enumerate(
            plan["entries"][completed_video_count:],
            start=completed_video_count + 1,
        ):
            next_info = next_infos[entry["logical_member"]]
            if entry["backend"] == "task309_shared_zip_member":
                archive_name = entry["shared_archive_name"]
                shared_info = shared_info_maps[archive_name].get(entry["shared_member"])
                if shared_info is None:
                    raise ValueError(f"Shared archive member disappeared: {entry['shared_member']}")
                next_size, next_sha = hash_member(next_archive, next_info)
                shared_size, shared_sha = hash_member(
                    shared_archives[archive_name], shared_info
                )
                if (
                    next_size != entry["bytes"]
                    or shared_size != entry["bytes"]
                    or next_sha != shared_sha
                ):
                    raise ValueError(
                        f"Cryptographic NExTVideo/Task309 mismatch: {entry['logical_member']}"
                    )
                archive_record = shared_records[archive_name]
                video_record = {
                    "logical_member": entry["logical_member"],
                    "vidor_relative_id": entry["vidor_relative_id"],
                    "backend": entry["backend"],
                    "bytes": entry["bytes"],
                    "sha256": next_sha,
                    "crc32": entry["nextvideo_crc32"],
                    "uri": archive_record["s3_uri"],
                    "version_id": archive_record["version_id"],
                    "archive_key": archive_record["key"],
                    "archive_sha256": archive_record["sha256"],
                    "archive_member": entry["shared_member"],
                    "cross_distribution_sha256_status": "PASS",
                }
                status = "SHARED_MEMBER_PASS"
            else:
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix="task311-nextvideo-", suffix=".mp4", dir=work_dir
                )
                os.close(descriptor)
                temporary = Path(temporary_name)
                temporary.unlink()
                try:
                    size, digest = materialize_member(next_archive, next_info, temporary)
                    if size != entry["bytes"]:
                        raise ValueError(
                            f"NExTVideo member length differs: {entry['logical_member']}"
                        )
                    record = put_file_create_only(
                        s3,
                        bucket=task_bucket,
                        key=task_prefix + entry["supplement_key"],
                        path=temporary,
                        expected_crc32=entry["nextvideo_crc32"],
                    )
                    if record["sha256"] != digest:
                        raise ValueError(
                            f"Task Raw upload digest differs: {entry['logical_member']}"
                        )
                    task_objects.append(stable_object_record(record))
                    video_record = {
                        "logical_member": entry["logical_member"],
                        "vidor_relative_id": entry["vidor_relative_id"],
                        "backend": entry["backend"],
                        "bytes": size,
                        "sha256": digest,
                        "crc32": entry["nextvideo_crc32"],
                        "uri": record["s3_uri"],
                        "version_id": record["version_id"],
                        "object_key": record["key"],
                        "full_readback_status": record["full_readback_status"],
                    }
                    status = record["status"]
                finally:
                    temporary.unlink(missing_ok=True)
            video_records.append(video_record)
            if index % 10 == 0 or index == len(plan["entries"]):
                write_json_atomic(
                    checkpoint_path,
                    seal_raw_checkpoint(
                        plan=plan,
                        intake_commit=intake_commit,
                        shared_archive_bindings=shared_archive_bindings,
                        video_records=video_records,
                        task_objects=task_objects,
                    ),
                )
            print(
                f"{status}\t{index}/{len(plan['entries'])}\t"
                f"{entry['logical_member']}\t{entry['bytes']}",
                flush=True,
            )

    if len(video_records) != EXPECTED_OFFICIAL_VIDEOS:
        raise ValueError("Composite video registry is incomplete")
    final_checkpoint = load_raw_checkpoint(
        checkpoint_path,
        plan=plan,
        intake_commit=intake_commit,
    )
    if (
        final_checkpoint is None
        or final_checkpoint["completed_video_count"] != EXPECTED_OFFICIAL_VIDEOS
    ):
        raise ValueError("Composite Raw checkpoint is incomplete")
    source_registry: dict[str, Any] = {
        "schema": "task311-composite-source-registry/1",
        "status": "PASS",
        "raw_intake_commit": intake_commit,
        "raw_checkpoint_schema": RAW_CHECKPOINT_SCHEMA,
        "raw_checkpoint_sha256": final_checkpoint["checkpoint_sha256"],
        "task_raw_prefix": RAW_S3_PREFIX + "/",
        "shared_video_raw_prefix": SHARED_VIDEO_RAW_S3_PREFIX + "/",
        "plan_sha256": plan["plan_sha256"],
        "source_inventory_sha256": plan["source_inventory_sha256"],
        "selection_sha256": plan["selection_sha256"],
        "video_count": len(video_records),
        "shared_video_count": sum(
            item["backend"] == "task309_shared_zip_member" for item in video_records
        ),
        "supplement_video_count": sum(
            item["backend"] == "task311_supplement_object" for item in video_records
        ),
        "shared_archives": [shared_records[name] for name, _, _ in VIDOR_VIDEO_ARCHIVES],
        "videos": video_records,
    }
    source_registry["registry_sha256"] = hashlib.sha256(
        canonical_bytes(source_registry)
    ).hexdigest()
    registry_record = put_bytes_create_only(
        s3,
        bucket=task_bucket,
        key=task_prefix + SOURCE_REGISTRY_KEY,
        payload=json_bytes(source_registry),
        content_type="application/json",
        metadata={"schema": source_registry["schema"]},
    )
    task_objects.append(stable_object_record(registry_record))

    sharing = {
        "schema": "tv2v-shared-raw-declaration/1",
        "raw_owner_task": "Task_309_video_object_relation_annotation",
        "first_builder_task": "Task_309_video_object_relation_annotation",
        "consumer_task": "Task_311_causal_video_question_answer_visualization",
        "task311_raw_intake_commit": intake_commit,
        "shared_video_raw_prefix": SHARED_VIDEO_RAW_S3_PREFIX + "/",
        "task311_supplement_raw_prefix": RAW_S3_PREFIX + "/",
        "shared_video_count": EXPECTED_SHARED_VIDEOS,
        "supplement_video_count": EXPECTED_SUPPLEMENT_VIDEOS,
        "duplication_policy": (
            "Task 311 read-only reuses every byte-identical Task 309 VidOR member; "
            "only NExTVideo members absent from Task 309 plus NExT-QA authority files "
            "are stored in the Task 311 supplement Raw"
        ),
        "reciprocal_readme_status": (
            "Task 309 worktree README and Task 311 README both declare the shared-video "
            "boundary; under the explicit fallback authorization Task 311 may create "
            "only an absent exact official VidOR video archive, with Task 309-compatible "
            "identity, tags, metadata, and create-only collision protection"
        ),
    }
    task_objects.append(
        stable_object_record(
            put_bytes_create_only(
                s3,
                bucket=task_bucket,
                key=task_prefix + SHARING_KEY,
                payload=json_bytes(sharing),
                content_type="application/json",
                metadata={"schema": sharing["schema"]},
            )
        )
    )

    manifest_objects = [
        {
            **{key: value for key, value in item.items() if key != "status"},
            "relative_key": item["key"].removeprefix(task_prefix),
            "verification": "PASS",
        }
        for item in task_objects
    ]
    manifest: dict[str, Any] = {
        "schema": "task311-composite-raw-inventory/1",
        "status": "PASS",
        "task_raw_prefix": RAW_S3_PREFIX + "/",
        "shared_video_raw_prefix": SHARED_VIDEO_RAW_S3_PREFIX + "/",
        "bucket_region": region,
        "bucket_versioning": versioning,
        "owner_tag": OWNER_TAG,
        "raw_intake_commit": intake_commit,
        "raw_checkpoint_schema": RAW_CHECKPOINT_SCHEMA,
        "raw_checkpoint_sha256": final_checkpoint["checkpoint_sha256"],
        "first_builder_task": "Task_309",
        "shared_owner_task": "Task_309",
        "supplement_owner_task": "Task_311",
        "official_oe_commit": OFFICIAL_OE_COMMIT,
        "official_mc_commit": OFFICIAL_MC_COMMIT,
        "plan_sha256": plan["plan_sha256"],
        "source_inventory_sha256": plan["source_inventory_sha256"],
        "source_registry_sha256": source_registry["registry_sha256"],
        "video_count": len(video_records),
        "shared_video_count": source_registry["shared_video_count"],
        "supplement_video_count": source_registry["supplement_video_count"],
        "shared_archives": source_registry["shared_archives"],
        "object_count": len(manifest_objects),
        "object_bytes": sum(item["bytes"] for item in manifest_objects),
        "objects": manifest_objects,
        "videos": video_records,
    }
    manifest["inventory_sha256"] = hashlib.sha256(
        canonical_bytes(
            {
                "shared_archives": manifest["shared_archives"],
                "objects": manifest_objects,
                "videos": video_records,
            }
        )
    ).hexdigest()
    manifest["manifest_sha256"] = hashlib.sha256(canonical_bytes(manifest)).hexdigest()
    write_json_same_or_fail(inventory_path, manifest)
    manifest_record = put_bytes_create_only(
        s3,
        bucket=task_bucket,
        key=task_prefix + RAW_MANIFEST_KEY,
        payload=inventory_path.read_bytes(),
        content_type="application/json",
        metadata={"schema": manifest["schema"]},
    )
    return {**manifest, "manifest_object": manifest_record}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oe-repo", type=Path, required=True)
    parser.add_argument("--qa-repo", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--bootstrap-missing-shared",
        action="store_true",
        help=(
            "Create only missing exact Task 309 VidOR video archives under the "
            "explicit Task 311 shared-Raw authorization"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    oe_repo = args.oe_repo.resolve()
    qa_repo = args.qa_repo.resolve()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    verify_repo(oe_repo, OFFICIAL_OE_COMMIT)
    verify_repo(qa_repo, OFFICIAL_MC_COMMIT)
    intake_commit = clean_git_head(TASK_ROOT.parents[2])
    dataset_root = source_layout(work_dir, oe_repo, qa_repo)
    plan, next_infos = build_plan(dataset_root)
    write_json_same_or_fail(args.plan.resolve(), plan)
    if not args.apply:
        if args.bootstrap_missing_shared:
            raise ValueError("--bootstrap-missing-shared requires --apply")
        print(
            json.dumps(
                {
                    "schema": plan["schema"],
                    "status": "PLANNED_NO_EXTERNAL_WRITE",
                    "video_count": plan["nextvideo_video_count"],
                    "shared_video_count": plan["shared_video_count"],
                    "supplement_video_count": plan["supplement_video_count"],
                    "plan_sha256": plan["plan_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0
    result = run_apply(
        plan=plan,
        next_infos=next_infos,
        oe_repo=oe_repo,
        qa_repo=qa_repo,
        work_dir=work_dir,
        inventory_path=args.inventory.resolve(),
        checkpoint_path=args.checkpoint.resolve(),
        profile=args.aws_profile,
        region=args.region,
        bootstrap_missing_shared=args.bootstrap_missing_shared,
        intake_commit=intake_commit,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "schema",
                    "status",
                    "video_count",
                    "shared_video_count",
                    "supplement_video_count",
                    "object_count",
                    "inventory_sha256",
                )
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ClientError,
        FileExistsError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        requests.RequestException,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
