#!/usr/bin/env python3
"""Create-only stage frozen TartanGround task archives into versioned Raw S3."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import http.client
import json
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.catalog import build_inventory, load_inventory  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.sources import parse_s3_uri, sha256_file  # noqa: E402


SINGLE_PUT_MAX_BYTES = 5_000_000_000
MULTIPART_PART_SIZE = 64 << 20
LOCAL_STAGE_BUDGET_BYTES = 32 << 30
LOCAL_STAGE_SAFETY_BYTES = 8 << 30
DOWNLOAD_ATTEMPTS = 5


def effective_local_stage_budget(filesystem_free_bytes: int) -> int:
    """Keep a fixed filesystem reserve and cap aggregate archive scratch."""
    available = filesystem_free_bytes - LOCAL_STAGE_SAFETY_BYTES
    if available <= 0:
        raise ValueError(
            "Raw staging filesystem lacks the required 8 GiB safety reserve: "
            f"free={filesystem_free_bytes}"
        )
    return min(LOCAL_STAGE_BUDGET_BYTES, available)


class ByteBudget:
    """Bound aggregate local archive bytes while retaining transfer parallelism."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("byte budget capacity must be positive")
        self.capacity = capacity
        self._used = 0
        self._condition = threading.Condition()

    @contextmanager
    def reserve(self, requested: int) -> Iterator[None]:
        if requested <= 0:
            raise ValueError("byte budget request must be positive")
        weight = min(requested, self.capacity)
        with self._condition:
            self._condition.wait_for(lambda: self._used + weight <= self.capacity)
            self._used += weight
        try:
            yield
        finally:
            with self._condition:
                self._used -= weight
                self._condition.notify_all()


def _upload_create_only(
    client: Any,
    bucket: str,
    key: str,
    archive: dict[str, Any],
    local: Path,
    *,
    single_put_max_bytes: int = SINGLE_PUT_MAX_BYTES,
    multipart_part_size: int = MULTIPART_PART_SIZE,
) -> dict[str, Any]:
    """Upload one verified local archive without ever replacing a live key."""
    common = {
        "Bucket": bucket,
        "Key": key,
        "ContentType": "application/zip",
        "Metadata": {
            "sha256": archive["sha256"],
            "upstream-revision": DEFAULT_CONFIG.upstream_revision,
            "upstream-path": archive["path"],
        },
        "ServerSideEncryption": "AES256",
        "Tagging": "Owner=task-owner&Task=Task_372",
    }
    if int(archive["bytes"]) <= single_put_max_bytes:
        checksum_b64 = base64.b64encode(bytes.fromhex(archive["sha256"])).decode("ascii")
        with local.open("rb") as body:
            return client.put_object(
                **common,
                Body=body,
                ContentLength=int(archive["bytes"]),
                ChecksumSHA256=checksum_b64,
                IfNoneMatch="*",
            )

    if multipart_part_size < 5 << 20:
        raise ValueError("multipart part size must be at least 5 MiB")
    created = client.create_multipart_upload(
        **common,
        ChecksumAlgorithm="SHA256",
        ChecksumType="COMPOSITE",
    )
    upload_id = created["UploadId"]
    completed = False
    try:
        parts: list[dict[str, Any]] = []
        with local.open("rb") as body:
            part_number = 1
            while payload := body.read(multipart_part_size):
                checksum_b64 = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
                response = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_number,
                    Body=payload,
                    ContentLength=len(payload),
                    ChecksumSHA256=checksum_b64,
                )
                part = {
                    "ETag": response["ETag"],
                    "PartNumber": part_number,
                    "ChecksumSHA256": response.get("ChecksumSHA256", checksum_b64),
                }
                parts.append(part)
                part_number += 1
        response = client.complete_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            IfNoneMatch="*",
            MpuObjectSize=int(archive["bytes"]),
            ChecksumType="COMPOSITE",
        )
        completed = True
        return response
    finally:
        if not completed:
            client.abort_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
            )


def existing_identity(client: Any, bucket: str, key: str, archive: dict[str, Any]) -> dict[str, Any] | None:
    from botocore.exceptions import ClientError

    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
            return None
        raise
    metadata = head.get("Metadata", {})
    if (
        int(head["ContentLength"]) != int(archive["bytes"])
        or metadata.get("sha256") != archive["sha256"]
        or metadata.get("upstream-revision") != DEFAULT_CONFIG.upstream_revision
        or metadata.get("upstream-path") != archive["path"]
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError(f"existing Raw object identity drift: s3://{bucket}/{key}")
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"Raw bucket did not return VersionId for s3://{bucket}/{key}")
    tags = client.get_object_tagging(Bucket=bucket, Key=key, VersionId=version_id)["TagSet"]
    tag_map = {item["Key"]: item["Value"] for item in tags}
    if tag_map.get("Owner") != "task-owner" or tag_map.get("Task") != "Task_372":
        raise ValueError(f"existing Raw object lacks frozen Owner/Task tags: s3://{bucket}/{key}")
    return {
        "uri": f"s3://{bucket}/{key}",
        "version_id": version_id,
        "etag": str(head["ETag"]).strip('"'),
        "bytes": int(head["ContentLength"]),
        "sha256": metadata["sha256"],
        "server_side_encryption": head.get("ServerSideEncryption", ""),
    }


def download_upstream(archive: dict[str, Any], destination: Path) -> None:
    quoted = urllib.parse.quote(str(archive["path"]), safe="/")
    url = (
        f"{DEFAULT_CONFIG.upstream_repository}/resolve/"
        f"{DEFAULT_CONFIG.upstream_revision}/{quoted}?download=true"
    )
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=180) as response, destination.open("xb") as target:
                shutil.copyfileobj(response, target, length=8 << 20)
            if destination.stat().st_size != int(archive["bytes"]):
                raise ValueError(f"upstream byte mismatch: {archive['path']}")
            if sha256_file(destination) != archive["sha256"]:
                raise ValueError(f"upstream SHA-256 mismatch: {archive['path']}")
            return
        except (http.client.HTTPException, OSError, urllib.error.URLError, ValueError):
            destination.unlink(missing_ok=True)
            if attempt + 1 == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(2**attempt)


def create_and_readback(
    client: Any,
    bucket: str,
    key: str,
    archive: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    local = work_dir / f"{archive['sha256']}.zip"
    try:
        download_upstream(archive, local)
        response = _upload_create_only(client, bucket, key, archive, local)
        version_id = response.get("VersionId")
        if not version_id:
            raise ValueError(f"S3 did not return a VersionId for s3://{bucket}/{key}")
        readback = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
        digest = hashlib.sha256()
        count = 0
        for chunk in iter(lambda: readback["Body"].read(8 << 20), b""):
            digest.update(chunk)
            count += len(chunk)
        if count != int(archive["bytes"]) or digest.hexdigest() != archive["sha256"]:
            raise ValueError(f"exact-VersionId Raw readback mismatch: s3://{bucket}/{key}")
        observed = existing_identity(client, bucket, key, archive)
        if observed is None or observed["version_id"] != version_id:
            raise ValueError(f"new Raw object is not the current exact version: s3://{bucket}/{key}")
        return observed
    finally:
        local.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output-inventory", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source-id", action="append", default=[])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("--workers must be between 1 and 16")

    import boto3

    inventory = load_inventory(args.inventory, require_complete=not args.source_id)
    rows = copy.deepcopy(inventory["sources"])
    selected = set(args.source_id)
    if selected - {row["source_id"] for row in rows}:
        raise ValueError("--source-id includes an unknown source")
    bucket, prefix = parse_s3_uri(DEFAULT_CONFIG.raw_s3_prefix)
    client = boto3.client("s3")
    records: list[dict[str, Any]] = []
    if args.work_root is not None:
        args.work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="task372-raw-stage-",
        dir=args.work_root,
    ) as temporary:
        work_dir = Path(temporary)
        filesystem_free_bytes = shutil.disk_usage(work_dir).free
        byte_budget = ByteBudget(effective_local_stage_budget(filesystem_free_bytes))
        jobs: list[tuple[dict[str, Any], str]] = []
        for row in rows:
            if selected and row["source_id"] not in selected:
                continue
            for modality in ("image", "depth"):
                jobs.append((row, modality))

        def stage_one(job: tuple[dict[str, Any], str]) -> dict[str, Any]:
            row, modality = job
            archive = row["archives"][modality]
            key = f"{prefix.rstrip('/')}/{archive['path']}"
            identity = existing_identity(client, bucket, key, archive)
            action = "REUSE_VERIFIED"
            if identity is None:
                action = "CREATE_REQUIRED"
                if args.apply:
                    with byte_budget.reserve(int(archive["bytes"])):
                        identity = create_and_readback(client, bucket, key, archive, work_dir)
                    action = "CREATED_AND_VERIFIED"
            if identity is not None:
                archive["raw_s3"] = identity
            return {
                "source_id": row["source_id"],
                "modality": modality,
                "action": action,
                "uri": f"s3://{bucket}/{key}",
                "bytes": archive["bytes"],
                "sha256": archive["sha256"],
                "version_id": identity["version_id"] if identity else None,
            }

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for record in executor.map(stage_one, jobs):
                records.append(record)
                print(json.dumps(record, sort_keys=True), flush=True)

    missing = [record for record in records if record["version_id"] is None]
    report = {
        "schema": "task372-raw-stage-report/1",
        "task_id": DEFAULT_CONFIG.task_id,
        "upstream_revision": DEFAULT_CONFIG.upstream_revision,
        "raw_prefix": DEFAULT_CONFIG.raw_s3_prefix,
        "apply": args.apply,
        "workers": args.workers,
        "work_root": str(args.work_root.resolve()) if args.work_root else tempfile.gettempdir(),
        "work_filesystem_free_bytes_at_start": filesystem_free_bytes,
        "configured_local_stage_budget_bytes": LOCAL_STAGE_BUDGET_BYTES,
        "local_stage_budget_bytes": byte_budget.capacity,
        "local_stage_safety_bytes": LOCAL_STAGE_SAFETY_BYTES,
        "archive_count": len(records),
        "missing_count": len(missing),
        "records": records,
        "status": "PASS" if not missing else "RAW_WRITE_AUTHORITY_REQUIRED",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if missing:
        print(json.dumps({"status": report["status"], "missing_count": len(missing)}))
        return 2
    if args.output_inventory is None:
        raise ValueError("--output-inventory is required after complete staging")
    formal = build_inventory(
        rows,
        complete_population=bool(inventory["complete_population"]),
    )
    args.output_inventory.parent.mkdir(parents=True, exist_ok=True)
    args.output_inventory.write_text(json.dumps(formal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "inventory_digest": formal["inventory_digest"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
