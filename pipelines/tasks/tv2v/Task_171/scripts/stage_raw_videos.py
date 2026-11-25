#!/usr/bin/env python3
"""Conditionally stage the exact AIST++ annotated video subset.

This intake utility is intentionally separate from the future sample renderer. It
accepts a frozen HEAD inventory, downloads each available refined AIST Dance DB
video, records a source SHA-256 and basic media facts, and writes only to the
Task_171 canonical Raw video prefix. Existing objects are accepted only when all
bound source facts and the S3 full-object checksum agree.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_VIDEO_PREFIX = (
    "raw/taxonomy/Task_171_human_skeleton_annotation_data-pipeline/"
    "aist-dance-db/v1.0.0/videos"
)
EXPECTED_INVENTORY_SCHEMA = "task171-aist-refined-video-head-inventory/1"
EXPECTED_RECORDS = 12_672
EXPECTED_AVAILABLE = 12_670
EXPECTED_MISSING = 2
EXPECTED_AVAILABLE_BYTES = 216_494_265_971
DOWNLOAD_ATTEMPTS = 5
COPY_CHUNK_BYTES = 8 * 1024 * 1024


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage Task_171 AIST refined videos to canonical Raw"
    )
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-items", type=int)
    parser.add_argument(
        "--video",
        dest="videos",
        action="append",
        help="stage only this exact available video name; repeat for multiple videos",
    )
    parser.add_argument(
        "--video-list",
        type=Path,
        help="UTF-8 file containing one exact available video name per non-empty line",
    )
    parser.add_argument(
        "--probe-existing",
        action="store_true",
        help="download and ffprobe selected existing Raw objects to backfill media receipts",
    )
    return parser.parse_args()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_inventory(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != EXPECTED_INVENTORY_SCHEMA:
        raise ValueError(f"unexpected inventory schema: {payload.get('schema')}")
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != EXPECTED_RECORDS:
        raise ValueError(
            f"expected {EXPECTED_RECORDS} inventory records, found "
            f"{len(records) if isinstance(records, list) else 'non-list'}"
        )
    available = [record for record in records if record.get("http_status") == 200]
    missing = [record for record in records if record.get("http_status") == 404]
    if len(available) != EXPECTED_AVAILABLE or len(missing) != EXPECTED_MISSING:
        raise ValueError(
            "frozen availability differs: "
            f"available={len(available)} missing={len(missing)}"
        )
    if sum(int(record["bytes"]) for record in available) != EXPECTED_AVAILABLE_BYTES:
        raise ValueError("frozen available byte count differs")
    identities = {(record["sequence"], record["view"]) for record in records}
    if len(identities) != EXPECTED_RECORDS:
        raise ValueError("duplicate sequence/view identity in source inventory")
    return records


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(COPY_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(record: dict[str, Any], destination: Path) -> str:
    expected_bytes = int(record["bytes"])
    last_error = ""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        digest = hashlib.sha256()
        observed_bytes = 0
        try:
            request = Request(
                record["source_url"],
                headers={"User-Agent": "Task-171-AIST-Raw-Stager/1"},
            )
            with urlopen(request, timeout=120) as response, destination.open("wb") as out:
                if response.status != 200:
                    raise OSError(f"unexpected HTTP status {response.status}")
                while True:
                    chunk = response.read(COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    observed_bytes += len(chunk)
            if observed_bytes != expected_bytes:
                raise OSError(
                    f"source bytes differ: {observed_bytes} != {expected_bytes}"
                )
            return digest.hexdigest()
        except (HTTPError, URLError, OSError, TimeoutError) as error:
            last_error = f"{type(error).__name__}: {error}"
            if destination.exists():
                destination.unlink()
            if attempt < DOWNLOAD_ATTEMPTS:
                time.sleep(attempt * 2)
    raise OSError(f"download failed after {DOWNLOAD_ATTEMPTS} attempts: {last_error}")


def _probe_video(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "stream=index,codec_type,codec_name,width,height,r_frame_rate,"
                "avg_frame_rate,nb_frames,duration:format=duration,size"
            ),
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    video_streams = [
        stream
        for stream in payload.get("streams", [])
        if stream.get("codec_type") == "video"
    ]
    if len(video_streams) != 1:
        raise ValueError(f"expected one video stream, found {len(video_streams)}")
    video = video_streams[0]
    width = int(video.get("width", 0))
    height = int(video.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid geometry: {width}x{height}")
    if int(payload.get("format", {}).get("size", 0)) != path.stat().st_size:
        raise ValueError("ffprobe format size differs from source file")
    return {
        "codec_name": video.get("codec_name"),
        "width": width,
        "height": height,
        "r_frame_rate": video.get("r_frame_rate"),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "nb_frames": int(video["nb_frames"]) if video.get("nb_frames") else None,
        "stream_duration": video.get("duration"),
        "format_duration": payload.get("format", {}).get("duration"),
        "stream_count": len(payload.get("streams", [])),
    }


def _head_or_none(client: Any, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(
            Bucket=RAW_BUCKET,
            Key=key,
            ChecksumMode="ENABLED",
        )
    except ClientError as error:
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = str(error.response.get("Error", {}).get("Code", ""))
        if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _validate_head(
    head: dict[str, Any],
    record: dict[str, Any],
    sha256: str | None,
) -> dict[str, Any]:
    metadata = dict(head.get("Metadata") or {})
    if int(head["ContentLength"]) != int(record["bytes"]):
        raise FileExistsError(f"existing Raw size differs for {record['video']}")
    expected_metadata = {
        "task-id": "Task_171",
        "source-release": "v1.0.0",
        "source-etag": record["etag"],
        "source-version-id": record["upstream_version_id"],
    }
    for name, value in expected_metadata.items():
        if metadata.get(name) != value:
            raise FileExistsError(
                f"existing Raw metadata {name} differs for {record['video']}"
            )
    bound_sha256 = metadata.get("source-sha256")
    if not bound_sha256 or (sha256 is not None and bound_sha256 != sha256):
        raise FileExistsError(
            f"existing Raw SHA-256 binding differs for {record['video']}"
        )
    expected_checksum = base64.b64encode(bytes.fromhex(bound_sha256)).decode("ascii")
    if head.get("ChecksumSHA256") != expected_checksum:
        raise FileExistsError(
            f"existing Raw service checksum differs for {record['video']}"
        )
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"missing S3 VersionId for {record['video']}")
    return {
        "uri": f"s3://{RAW_BUCKET}/{RAW_VIDEO_PREFIX}/{record['video']}",
        "key": f"{RAW_VIDEO_PREFIX}/{record['video']}",
        "bytes": int(head["ContentLength"]),
        "sha256": bound_sha256,
        "checksum_sha256_base64": head["ChecksumSHA256"],
        "etag": str(head.get("ETag", "")).strip('"'),
        "version_id": version_id,
        "server_side_encryption": head.get("ServerSideEncryption"),
    }


def _put_video(
    client: Any,
    path: Path,
    record: dict[str, Any],
    sha256: str,
) -> None:
    key = f"{RAW_VIDEO_PREFIX}/{record['video']}"
    checksum = base64.b64encode(bytes.fromhex(sha256)).decode("ascii")
    metadata = {
        "task-id": "Task_171",
        "source-release": "v1.0.0",
        "source-sha256": sha256,
        "source-etag": record["etag"],
        "source-version-id": record["upstream_version_id"],
    }
    with path.open("rb") as stream:
        client.put_object(
            Bucket=RAW_BUCKET,
            Key=key,
            Body=stream,
            ContentLength=int(record["bytes"]),
            ContentType="video/mp4",
            ChecksumSHA256=checksum,
            IfNoneMatch="*",
            Metadata=metadata,
            ServerSideEncryption="AES256",
        )


def _stage_one(
    client: Any,
    record: dict[str, Any],
    download_dir: Path,
    probe_existing: bool,
) -> dict[str, Any]:
    key = f"{RAW_VIDEO_PREFIX}/{record['video']}"
    head = _head_or_none(client, key)
    if head is not None and not probe_existing:
        remote = _validate_head(head, record, None)
        return {
            "created_at_utc": _utc_now(),
            "status": "verified-existing",
            "source": record,
            "media": None,
            "raw": remote,
        }

    temporary = download_dir / f"{record['video']}.part"
    if temporary.exists():
        temporary.unlink()
    sha256 = _download(record, temporary)
    if _file_sha256(temporary) != sha256:
        raise ValueError(f"repeat local SHA-256 differs for {record['video']}")
    media = _probe_video(temporary)
    if head is not None:
        remote = _validate_head(head, record, sha256)
        temporary.unlink()
        return {
            "created_at_utc": _utc_now(),
            "status": "verified-existing",
            "source": record,
            "media": media,
            "raw": remote,
        }
    try:
        _put_video(client, temporary, record, sha256)
    except ClientError as error:
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        code = str(error.response.get("Error", {}).get("Code", ""))
        if status not in {409, 412} and code not in {
            "PreconditionFailed",
            "ConditionalRequestConflict",
        }:
            raise
    head = _head_or_none(client, key)
    if head is None:
        raise ValueError(f"Raw object absent after put: {record['video']}")
    remote = _validate_head(head, record, sha256)
    temporary.unlink()
    return {
        "created_at_utc": _utc_now(),
        "status": "uploaded",
        "source": record,
        "media": media,
        "raw": remote,
    }


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise FileExistsError(f"refusing different summary: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8")


def main() -> None:
    args = _parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.max_items is not None and args.max_items <= 0:
        raise ValueError("--max-items must be positive")
    records = _load_inventory(args.inventory.resolve())
    available = [record for record in records if record["http_status"] == 200]
    requested = set(args.videos or [])
    if args.video_list:
        requested.update(
            line.strip()
            for line in args.video_list.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if requested:
        available = [record for record in available if record["video"] in requested]
        found = {record["video"] for record in available}
        if found != requested:
            raise ValueError(f"unknown or unavailable --video values: {requested - found}")
    if args.max_items is not None:
        available = available[: args.max_items]

    args.work_dir.mkdir(parents=True, exist_ok=True)
    download_dir = args.work_dir / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)
    args.receipts.parent.mkdir(parents=True, exist_ok=True)
    if args.summary.exists():
        raise FileExistsError(f"refusing existing run summary: {args.summary}")

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    client = session.client(
        "s3",
        config=Config(
            max_pool_connections=max(args.workers, 10),
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )
    write_lock = threading.Lock()
    counts = {"uploaded": 0, "verified-existing": 0, "error": 0}
    completed_bytes = 0
    failures: list[dict[str, str]] = []
    started_at = _utc_now()

    with args.receipts.open("a", encoding="utf-8") as receipt_stream:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_record = {
                executor.submit(
                    _stage_one,
                    client,
                    record,
                    download_dir,
                    args.probe_existing,
                ): record
                for record in available
            }
            for index, future in enumerate(as_completed(future_to_record), start=1):
                record = future_to_record[future]
                try:
                    receipt = future.result()
                except Exception as error:  # preserve remaining independent intake
                    receipt = {
                        "created_at_utc": _utc_now(),
                        "status": "error",
                        "source": record,
                        "error": f"{type(error).__name__}: {error}",
                    }
                    failures.append(
                        {"video": record["video"], "error": receipt["error"]}
                    )
                with write_lock:
                    receipt_stream.write(
                        json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    receipt_stream.flush()
                    counts[receipt["status"]] += 1
                    if receipt["status"] != "error":
                        completed_bytes += int(record["bytes"])
                    if index % 25 == 0 or index == len(available):
                        print(
                            json.dumps(
                                {
                                    "progress": f"{index}/{len(available)}",
                                    "counts": counts,
                                    "completed_bytes": completed_bytes,
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )

    summary = {
        "schema": "task171-aist-refined-video-raw-stage-run/1",
        "started_at_utc": started_at,
        "completed_at_utc": _utc_now(),
        "inventory": str(args.inventory.resolve()),
        "raw_prefix": f"s3://{RAW_BUCKET}/{RAW_VIDEO_PREFIX}/",
        "selected_count": len(available),
        "selected_bytes": sum(int(record["bytes"]) for record in available),
        "counts": counts,
        "completed_bytes": completed_bytes,
        "failures": failures,
        "result": "PASS" if not failures else "FAIL",
    }
    _write_summary(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
