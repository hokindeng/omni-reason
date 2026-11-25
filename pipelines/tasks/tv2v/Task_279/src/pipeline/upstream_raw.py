"""Resumable complete-upstream Raw staging for Task279 v0.8."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from .upstream_full_plan import (
    RAW_BUCKET,
    RAW_PREFIX,
    canonical_sha256,
    validate_upstream_full_plan,
    validate_upstream_raw_transfer_plan,
)


RAW_INVENTORY_SCHEMA = "task279-upstream-full-raw-inventory/1"
RAW_PROGRESS_SCHEMA = "task279-upstream-raw-transfer-progress/1"
ALLOWED_HOSTS = frozenset({"www.modelscope.cn", "cdn-lfs-cn-1.modelscope.cn"})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
CHUNK_BYTES = 8 * 1024 * 1024
MAX_REDIRECTS = 5


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def _write_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"stale temporary output requires inspection: {temporary}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_final(path: Path, value: Any) -> None:
    payload = _json_bytes(value)
    if path.is_symlink():
        raise FileExistsError(f"refusing symlink output: {path}")
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing different existing output: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _checksum_b64(sha256: str) -> str:
    return base64.b64encode(bytes.fromhex(sha256)).decode("ascii")


def _error_code(error: BaseException) -> tuple[str, int | None]:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return "", None
    code = str(response.get("Error", {}).get("Code") or "")
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code, status if isinstance(status, int) else None


def _validate_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in ALLOWED_HOSTS
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.fragment
    ):
        raise ValueError("Raw source URL leaves the pinned HTTPS host set")
    return url


def _sha256_prefix(path: Path) -> tuple[hashlib._Hash, int]:
    digest = hashlib.sha256()
    size = 0
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise FileExistsError(f"Raw partial path is unsafe: {path}")
        with path.open("rb") as stream:
            while block := stream.read(CHUNK_BYTES):
                digest.update(block)
                size += len(block)
    return digest, size


def download_exact(session: Any, item: dict[str, Any], destination: Path) -> None:
    """Download or resume one pinned object and verify its complete SHA-256."""

    digest, offset = _sha256_prefix(destination)
    expected_size = item["size_bytes"]
    if offset > expected_size:
        raise ValueError("Raw partial payload is larger than its pinned identity")
    if offset == expected_size:
        if digest.hexdigest() != item["sha256"]:
            raise ValueError("complete Raw partial payload has the wrong SHA-256")
        return

    url = _validate_url(item["source_url"])
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    response = None
    for _ in range(MAX_REDIRECTS + 1):
        response = session.get(
            url,
            headers=headers,
            stream=True,
            allow_redirects=False,
            timeout=(15, 180),
        )
        if response.status_code not in REDIRECT_STATUSES:
            break
        location = response.headers.get("Location")
        response.close()
        if not isinstance(location, str) or not location:
            raise ValueError("Raw source redirect has no Location")
        url = _validate_url(urljoin(url, location))
    if response is None or response.status_code not in ({206} if offset else {200}):
        if response is not None:
            response.close()
        raise ValueError("Raw source returned an unexpected HTTP status")
    expected_remaining = expected_size - offset
    length = response.headers.get("Content-Length")
    if length is not None and int(length) != expected_remaining:
        response.close()
        raise ValueError("Raw source Content-Length differs from pinned size")
    if offset:
        expected_range = f"bytes {offset}-{expected_size - 1}/{expected_size}"
        if response.headers.get("Content-Range") != expected_range:
            response.close()
            raise ValueError("Raw resume response has the wrong Content-Range")

    destination.parent.mkdir(parents=True, exist_ok=True)
    written = offset
    try:
        with destination.open("ab" if offset else "xb") as stream:
            for block in response.iter_content(chunk_size=CHUNK_BYTES):
                if not isinstance(block, bytes) or not block:
                    continue
                stream.write(block)
                digest.update(block)
                written += len(block)
                if written > expected_size:
                    raise ValueError("Raw source exceeded its pinned size")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        response.close()
    if written != expected_size or digest.hexdigest() != item["sha256"]:
        raise ValueError("downloaded Raw source differs from its pinned identity")


def _head_exact(client: Any, item: dict[str, Any]) -> dict[str, Any] | None:
    try:
        head = client.head_object(
            Bucket=RAW_BUCKET,
            Key=item["s3_key"],
            ChecksumMode="ENABLED",
        )
    except Exception as error:  # botocore is injected only by the runtime CLI
        code, status = _error_code(error)
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return None
        raise
    if (
        int(head.get("ContentLength", -1)) != item["size_bytes"]
        or head.get("Metadata") != {"sha256": item["sha256"]}
        or head.get("ContentType") != item["content_type"]
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("ChecksumSHA256") not in (None, _checksum_b64(item["sha256"]))
        or not isinstance(head.get("VersionId"), str)
        or not head["VersionId"]
    ):
        raise FileExistsError(f"canonical Raw collision differs: {item['s3_uri']}")
    return head


def _readback_exact(client: Any, item: dict[str, Any], head: dict[str, Any]) -> None:
    response = client.get_object(
        Bucket=RAW_BUCKET,
        Key=item["s3_key"],
        VersionId=head["VersionId"],
        ChecksumMode="ENABLED",
    )
    if (
        response.get("VersionId") != head["VersionId"]
        or int(response.get("ContentLength", -1)) != item["size_bytes"]
        or response.get("ChecksumSHA256") not in (None, _checksum_b64(item["sha256"]))
    ):
        raise ValueError("canonical Raw exact-version response identity differs")
    digest = hashlib.sha256()
    size = 0
    body = response["Body"]
    try:
        while block := body.read(CHUNK_BYTES):
            digest.update(block)
            size += len(block)
    finally:
        body.close()
    if size != item["size_bytes"] or digest.hexdigest() != item["sha256"]:
        raise ValueError("canonical Raw exact-version readback differs")


def _inventory_row(item: dict[str, Any], head: dict[str, Any]) -> dict[str, Any]:
    last_modified = head.get("LastModified")
    return {
        **{key: value for key, value in item.items() if key != "source_url"},
        "version_id": head["VersionId"],
        "etag": str(head.get("ETag") or "").strip('"'),
        "last_modified": (
            last_modified.isoformat() if hasattr(last_modified, "isoformat") else None
        ),
    }


def stage_one(client: Any, session: Any, item: dict[str, Any], work_root: Path) -> dict[str, Any]:
    """Verify-and-skip an exact object, otherwise conditionally create it."""

    head = _head_exact(client, item)
    if head is None:
        part = work_root / f"{item['sha256']}.part"
        download_exact(session, item, part)
        with part.open("rb") as stream:
            try:
                client.put_object(
                    Bucket=RAW_BUCKET,
                    Key=item["s3_key"],
                    Body=stream,
                    ContentLength=item["size_bytes"],
                    ContentType=item["content_type"],
                    Metadata={"sha256": item["sha256"]},
                    ChecksumSHA256=_checksum_b64(item["sha256"]),
                    ServerSideEncryption="AES256",
                    IfNoneMatch="*",
                )
            except Exception as error:
                code, status = _error_code(error)
                if code not in {"PreconditionFailed", "ConditionalRequestConflict"} and status not in {409, 412}:
                    raise
        head = _head_exact(client, item)
        if head is None:
            raise ValueError("canonical Raw object is absent after conditional PUT")
        _readback_exact(client, item, head)
        part.unlink()
    else:
        _readback_exact(client, item, head)
    return _inventory_row(item, head)


def validate_upstream_raw_inventory(
    inventory: dict[str, Any], *, transfer_plan: dict[str, Any], full_plan: dict[str, Any]
) -> None:
    validate_upstream_raw_transfer_plan(transfer_plan, full_plan=full_plan)
    unsigned = dict(inventory)
    digest = unsigned.pop("raw_inventory_sha256", None)
    objects = inventory.get("objects")
    planned = transfer_plan["objects"]
    if (
        inventory.get("schema_version") != RAW_INVENTORY_SCHEMA
        or inventory.get("bucket") != RAW_BUCKET
        or inventory.get("raw_prefix") != RAW_PREFIX
        or inventory.get("upstream_full_plan_sha256") != full_plan["full_plan_sha256"]
        or inventory.get("raw_transfer_plan_sha256")
        != transfer_plan["raw_transfer_plan_sha256"]
        or inventory.get("trajectory_count") != 7_104
        or inventory.get("annotation_count") != 50
        or inventory.get("object_count") != 7_154
        or inventory.get("total_bytes") != transfer_plan["total_bytes"]
        or inventory.get("read_only_snapshot") is not True
        or inventory.get("full_exact_version_readback") is not True
        or inventory.get("valid") is not True
        or not isinstance(objects, list)
        or len(objects) != len(planned)
        or digest != canonical_sha256(unsigned)
    ):
        raise ValueError("Raw inventory violates the complete-upstream v0.8 contract")
    for observed, expected in zip(objects, planned, strict=True):
        for key in (
            "role", "repository", "revision", "task_family", "upstream_relative_path",
            "relative_path", "s3_key", "s3_uri", "size_bytes", "sha256", "content_type",
        ):
            if observed.get(key) != expected.get(key):
                raise ValueError("Raw inventory object differs from the reviewed transfer plan")
        if not isinstance(observed.get("version_id"), str) or not observed["version_id"]:
            raise ValueError("Raw inventory object has no exact VersionId")


def stage_complete_raw(
    *,
    client: Any,
    session_factory: Any,
    full_plan: dict[str, Any],
    transfer_plan: dict[str, Any],
    work_root: Path,
    progress_output: Path,
    inventory_output: Path,
    workers: int,
) -> dict[str, Any]:
    """Stage the exact plan with bounded parallelism and durable progress."""

    validate_upstream_raw_transfer_plan(transfer_plan, full_plan=full_plan)
    if workers < 1 or workers > 32:
        raise ValueError("Raw workers must be between 1 and 32")
    work_root.mkdir(parents=True, exist_ok=True)
    if work_root.is_symlink():
        raise ValueError("Raw work root must not be a symlink")
    completed: dict[str, dict[str, Any]] = {}
    if progress_output.exists():
        progress = json.loads(progress_output.read_text(encoding="utf-8"))
        unsigned_progress = dict(progress)
        progress_digest = unsigned_progress.pop("progress_sha256", None)
        if (
            progress.get("schema_version") != RAW_PROGRESS_SCHEMA
            or progress.get("raw_transfer_plan_sha256")
            != transfer_plan["raw_transfer_plan_sha256"]
            or not isinstance(progress.get("completed"), list)
            or progress_digest != canonical_sha256(unsigned_progress)
        ):
            raise ValueError("Raw progress does not bind the current transfer plan")
        planned_by_key = {item["s3_key"]: item for item in transfer_plan["objects"]}
        for row in progress["completed"]:
            if not isinstance(row, dict) or row.get("s3_key") not in planned_by_key:
                raise ValueError("Raw progress contains an unplanned object")
            expected = planned_by_key[row["s3_key"]]
            for key, value in expected.items():
                if key != "source_url" and row.get(key) != value:
                    raise ValueError("Raw progress object differs from transfer plan")
            if not isinstance(row.get("version_id"), str) or not row["version_id"]:
                raise ValueError("Raw progress object has no exact VersionId")
            if row["s3_key"] in completed:
                raise ValueError("Raw progress contains a duplicate object")
            live = _head_exact(client, expected)
            if (
                live is None
                or live.get("VersionId") != row["version_id"]
                or str(live.get("ETag") or "").strip('"') != row.get("etag")
            ):
                raise ValueError("Raw progress exact S3 version is no longer current")
            completed[row["s3_key"]] = row
    lock = threading.Lock()

    def save() -> None:
        rows = [completed[key] for key in sorted(completed, key=lambda value: value.encode("utf-8"))]
        value = {
            "schema_version": RAW_PROGRESS_SCHEMA,
            "raw_transfer_plan_sha256": transfer_plan["raw_transfer_plan_sha256"],
            "completed_count": len(rows),
            "completed_bytes": sum(item["size_bytes"] for item in rows),
            "completed": rows,
        }
        value["progress_sha256"] = canonical_sha256(value)
        _write_atomic(progress_output, value)

    pending = [item for item in transfer_plan["objects"] if item["s3_key"] not in completed]

    def run(item: dict[str, Any]) -> dict[str, Any]:
        session = session_factory()
        try:
            return stage_one(client, session, item, work_root)
        finally:
            session.close()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run, item): item for item in pending}
        for future in as_completed(futures):
            row = future.result()
            with lock:
                completed[row["s3_key"]] = row
                save()

    rows = [completed[item["s3_key"]] for item in transfer_plan["objects"]]
    inventory: dict[str, Any] = {
        "schema_version": RAW_INVENTORY_SCHEMA,
        "task": dict(full_plan["task"]),
        "bucket": RAW_BUCKET,
        "raw_prefix": RAW_PREFIX,
        "source_repository": transfer_plan["source_repository"],
        "source_revision": transfer_plan["source_revision"],
        "annotation_repository": transfer_plan["annotation_repository"],
        "annotation_revision": transfer_plan["annotation_revision"],
        "upstream_full_plan_sha256": full_plan["full_plan_sha256"],
        "raw_transfer_plan_sha256": transfer_plan["raw_transfer_plan_sha256"],
        "object_count": 7_154,
        "trajectory_count": 7_104,
        "annotation_count": 50,
        "total_bytes": transfer_plan["total_bytes"],
        "objects": rows,
        "read_only_snapshot": True,
        "full_exact_version_readback": True,
        "valid": True,
    }
    inventory["raw_inventory_sha256"] = canonical_sha256(inventory)
    validate_upstream_raw_inventory(
        inventory, transfer_plan=transfer_plan, full_plan=full_plan
    )
    _write_final(inventory_output, inventory)
    return inventory
