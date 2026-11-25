#!/usr/bin/env python3
"""Download the exact HazeWorld ZIP with concurrent, durable HTTP ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_ETAG,
    SOURCE_ARCHIVE_LAST_MODIFIED,
    SOURCE_ARCHIVE_URL,
)
from src.pipeline.source import sha256_file  # noqa: E402


STATE_SCHEMA = "task132-range-download-state/1"
AUDIT_SCHEMA = "task132-archive-download-audit/1"
USER_AGENT = "Task132-Workflow3.5/1.0"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the frozen Task 132 HazeWorld archive"
    )
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=positive_int, default=8)
    parser.add_argument("--chunk-size-mib", type=positive_int, default=64)
    parser.add_argument(
        "--max-chunks",
        type=positive_int,
        help="testing/resume guard: process at most this many pending chunks",
    )
    return parser.parse_args()


def canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(canonical_json(value))
    temporary.replace(path)


def remote_identity() -> dict[str, Any]:
    request = urllib.request.Request(
        SOURCE_ARCHIVE_URL,
        method="HEAD",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        identity = {
            "status": response.status,
            "bytes": int(response.headers["Content-Length"]),
            "last_modified": response.headers.get("Last-Modified"),
            "etag": response.headers.get("ETag"),
            "accept_ranges": response.headers.get("Accept-Ranges"),
        }
    if identity != {
        "status": 200,
        "bytes": SOURCE_ARCHIVE_BYTES,
        "last_modified": SOURCE_ARCHIVE_LAST_MODIFIED,
        "etag": SOURCE_ARCHIVE_ETAG,
        "accept_ranges": "bytes",
    }:
        raise ValueError(f"remote HazeWorld identity drifted: {identity}")
    return identity


def initial_state(chunk_size: int, chunk_count: int) -> dict[str, Any]:
    return {
        "schema_version": STATE_SCHEMA,
        "url": SOURCE_ARCHIVE_URL,
        "bytes": SOURCE_ARCHIVE_BYTES,
        "last_modified": SOURCE_ARCHIVE_LAST_MODIFIED,
        "etag": SOURCE_ARCHIVE_ETAG,
        "chunk_size": chunk_size,
        "chunk_count": chunk_count,
        "completed": {},
    }


def load_or_create_state(
    destination: Path,
    state_path: Path,
    *,
    chunk_size: int,
    chunk_count: int,
) -> dict[str, Any]:
    expected = initial_state(chunk_size, chunk_count)
    if state_path.exists():
        if not destination.is_file():
            raise FileNotFoundError(
                f"download state exists without its sparse file: {state_path}"
            )
        state = json.loads(state_path.read_text(encoding="utf-8"))
        for field in (
            "schema_version",
            "url",
            "bytes",
            "last_modified",
            "etag",
            "chunk_size",
            "chunk_count",
        ):
            if state.get(field) != expected[field]:
                raise ValueError(f"download state {field} differs from Task 132")
        completed = state.get("completed")
        if not isinstance(completed, dict):
            raise ValueError("download state completed field is invalid")
        if any(
            not key.isdigit()
            or not isinstance(value, str)
            or len(value) != 64
            or int(key) >= chunk_count
            for key, value in completed.items()
        ):
            raise ValueError("download state contains an invalid chunk record")
        if destination.stat().st_size != SOURCE_ARCHIVE_BYTES:
            raise ValueError("sparse archive size differs from Task 132")
        return state
    if destination.exists() and destination.stat().st_size != 0:
        raise FileExistsError(
            f"untracked archive destination will not be overwritten: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        os.ftruncate(descriptor, SOURCE_ARCHIVE_BYTES)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    write_json_atomic(state_path, expected)
    return expected


def pwrite_all(descriptor: int, value: bytes, offset: int) -> None:
    written = 0
    while written < len(value):
        count = os.pwrite(descriptor, value[written:], offset + written)
        if count <= 0:
            raise OSError("pwrite did not make progress")
        written += count


def download_chunk(
    descriptor: int,
    index: int,
    *,
    chunk_size: int,
) -> str:
    start = index * chunk_size
    end = min(SOURCE_ARCHIVE_BYTES, start + chunk_size) - 1
    expected_bytes = end - start + 1
    expected_content_range = f"bytes {start}-{end}/{SOURCE_ARCHIVE_BYTES}"
    last_error: Exception | None = None
    for attempt in range(1, 6):
        request = urllib.request.Request(
            SOURCE_ARCHIVE_URL,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": USER_AGENT,
                "Accept-Encoding": "identity",
            },
        )
        try:
            digest = hashlib.sha256()
            received = 0
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise ValueError(f"chunk {index} HTTP status is {response.status}")
                if response.headers.get("Content-Range") != expected_content_range:
                    raise ValueError(f"chunk {index} Content-Range mismatch")
                while True:
                    value = response.read(8 * 1024 * 1024)
                    if not value:
                        break
                    if received + len(value) > expected_bytes:
                        raise ValueError(f"chunk {index} exceeded its byte range")
                    pwrite_all(descriptor, value, start + received)
                    digest.update(value)
                    received += len(value)
            if received != expected_bytes:
                raise ValueError(
                    f"chunk {index} bytes {received} != {expected_bytes}"
                )
            return digest.hexdigest()
        except Exception as error:
            last_error = error
            if attempt == 5:
                break
            time.sleep(min(2**attempt, 30))
    assert last_error is not None
    raise RuntimeError(f"chunk {index} failed after five attempts") from last_error


def main() -> None:
    args = parse_args()
    if not 1 <= args.workers <= 16:
        raise SystemExit("workers must be in 1..16")
    if not 8 <= args.chunk_size_mib <= 1024:
        raise SystemExit("chunk-size-mib must be in 8..1024")
    destination = args.destination.resolve()
    state_path = destination.with_name(f"{destination.name}.download-state.json")
    audit_path = destination.with_name(f"{destination.name}.download-audit.json")
    identity = remote_identity()
    chunk_size = args.chunk_size_mib * 1024 * 1024
    chunk_count = math.ceil(SOURCE_ARCHIVE_BYTES / chunk_size)
    state = load_or_create_state(
        destination,
        state_path,
        chunk_size=chunk_size,
        chunk_count=chunk_count,
    )
    completed: dict[str, str] = state["completed"]
    pending = [index for index in range(chunk_count) if str(index) not in completed]
    if args.max_chunks is not None:
        pending = pending[: args.max_chunks]
    started = time.monotonic()
    state_lock = threading.Lock()
    descriptor = os.open(destination, os.O_RDWR)
    try:
        with ThreadPoolExecutor(
            max_workers=args.workers,
            thread_name_prefix="task132-download",
        ) as executor:
            futures = {
                executor.submit(
                    download_chunk,
                    descriptor,
                    index,
                    chunk_size=chunk_size,
                ): index
                for index in pending
            }
            for future in as_completed(futures):
                index = futures[future]
                digest = future.result()
                with state_lock:
                    os.fsync(descriptor)
                    completed[str(index)] = digest
                    state["completed"] = {
                        key: completed[key]
                        for key in sorted(completed, key=int)
                    }
                    write_json_atomic(state_path, state)
                    print(
                        f"completed chunk {len(completed)}/{chunk_count} "
                        f"(index {index})",
                        flush=True,
                    )
    finally:
        os.close(descriptor)

    if len(completed) != chunk_count:
        print(
            json.dumps(
                {
                    "status": "PARTIAL",
                    "completed_chunks": len(completed),
                    "chunk_count": chunk_count,
                    "elapsed_seconds": time.monotonic() - started,
                    "state": str(state_path),
                }
            )
        )
        return

    archive_sha256 = sha256_file(destination)
    audit = {
        "schema_version": AUDIT_SCHEMA,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": SOURCE_ARCHIVE_URL,
        "destination": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": archive_sha256,
        "last_modified": identity["last_modified"],
        "etag": identity["etag"],
        "chunk_size": chunk_size,
        "chunk_count": chunk_count,
        "workers": args.workers,
        "elapsed_seconds_this_invocation": time.monotonic() - started,
        "complete": True,
    }
    write_json_atomic(audit_path, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
