#!/usr/bin/env python3
"""Stage exact official ARKitScenes ZIPs into versioned canonical Raw."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import build_inventory, load_inventory
from src.pipeline.config import DEFAULT_CONFIG
from src.pipeline.storage import S3Store, parse_s3_uri, sha256_file

SOURCE_INVENTORY_URI = f"{DEFAULT_CONFIG.raw_s3_prefix}_SOURCE_INVENTORY.json"


def _download_official(
    url: str,
    destination: Path,
    *,
    expected_bytes: int,
    expected_etag: str,
    attempts: int = 6,
) -> str:
    last_error: Exception | None = None
    for attempt in range(attempts):
        partial = destination.with_name(f".{destination.name}.partial")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "tv2v-task254-raw-stage/1"}
            )
            digest = hashlib.sha256()
            written = 0
            with urllib.request.urlopen(request, timeout=120) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) != expected_bytes:
                    raise ValueError(f"upstream Content-Length drift for {url}")
                observed_etag = str(response.headers.get("ETag") or "").strip('"')
                if observed_etag != expected_etag:
                    raise ValueError(f"upstream ETag drift for {url}")
                with partial.open("wb") as handle:
                    while chunk := response.read(8 * 1024 * 1024):
                        handle.write(chunk)
                        digest.update(chunk)
                        written += len(chunk)
            if written != expected_bytes:
                raise ValueError(f"upstream byte count drift for {url}")
            partial.replace(destination)
            return digest.hexdigest()
        except (
            OSError,
            http.client.IncompleteRead,
            urllib.error.URLError,
            ValueError,
        ) as error:
            last_error = error
            if partial.exists():
                partial.unlink()
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"failed to download official archive {url}: {last_error}")


def _raw_uri(split: str, video_id: str) -> str:
    return f"{DEFAULT_CONFIG.raw_s3_prefix}{split}/{video_id}.zip"


def _is_enriched(row: dict[str, Any]) -> bool:
    archive = row.get("source_archive")
    return isinstance(archive, dict) and all(
        archive.get(name)
        for name in ("s3_uri", "bytes", "sha256", "etag", "version_id")
    )


def _stage_one(
    source_row: dict[str, Any],
    *,
    resume_row: dict[str, Any] | None,
    work_root: Path,
    store: S3Store,
) -> dict[str, Any]:
    row = dict(source_row)
    split = str(row["split"])
    video_id = str(row["video_id"])
    official = dict(row["source_archive"])
    uri = _raw_uri(split, video_id)
    sequence_work = Path(tempfile.mkdtemp(prefix=f"{split}-{video_id}-", dir=work_root))
    try:
        readback = sequence_work / f"{video_id}.readback.zip"
        if resume_row is not None:
            if resume_row.get("pair_manifest_sha256") != row.get("pair_manifest_sha256"):
                raise ValueError(f"resume pair-manifest drift for {split}/{video_id}")
            if not _is_enriched(resume_row):
                raise ValueError(f"resume row lacks Raw identity for {split}/{video_id}")
            archive = dict(resume_row["source_archive"])
            if archive["s3_uri"] != uri or int(archive["upstream_bytes"]) != int(
                official["bytes"]
            ):
                raise ValueError(f"resume Raw/upstream identity drift for {split}/{video_id}")
            current = store.head_current(uri)
            if current is None or current.get("VersionId") != archive["version_id"]:
                raise ValueError(f"canonical Raw current version drift for {split}/{video_id}")
            observed = store.download_version(
                uri=uri,
                version_id=str(archive["version_id"]),
                destination=readback,
                expected_bytes=int(archive["bytes"]),
                expected_sha256=str(archive["sha256"]),
            )
            if observed.etag != archive["etag"]:
                raise ValueError(f"canonical Raw ETag drift for {split}/{video_id}")
            return dict(resume_row)
        if store.head_current(uri) is not None:
            raise FileExistsError(
                f"unbound object already exists at canonical Raw key {uri}; refusing overwrite"
            )
        archive_path = sequence_work / f"{video_id}.zip"
        sha256 = _download_official(
            str(official["upstream_url"]),
            archive_path,
            expected_bytes=int(official["bytes"]),
            expected_etag=str(official["etag"]),
        )
        identity = store.put_file_no_overwrite(
            archive_path,
            uri=uri,
            content_type="application/zip",
            metadata={
                "source": "apple-arkitscenes-3dod",
                "upstream-etag": str(official["etag"]),
                "video-id": video_id,
                "split": split,
            },
        )
        if identity.sha256 != sha256:
            raise AssertionError(f"uploaded Raw SHA-256 drift for {split}/{video_id}")
        observed = store.download_version(
            uri=uri,
            version_id=identity.version_id,
            destination=readback,
            expected_bytes=identity.bytes,
            expected_sha256=identity.sha256,
        )
        if observed.etag != identity.etag:
            raise ValueError(f"Raw readback ETag drift for {split}/{video_id}")
        row["source_archive"] = {
            "upstream_url": official["upstream_url"],
            "upstream_bytes": official["bytes"],
            "upstream_etag": official["etag"],
            "upstream_last_modified": official["last_modified"],
            **identity.metadata_dict(),
            "complete_get_readback_verified": True,
        }
        return row
    finally:
        shutil.rmtree(sequence_work)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--output-inventory", type=Path, required=True)
    parser.add_argument("--receipt-output", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source = load_inventory(args.source_inventory, require_complete=True)
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    args.work_root.mkdir(parents=True, exist_ok=True)
    bucket, prefix = parse_s3_uri(DEFAULT_CONFIG.raw_s3_prefix)
    store = S3Store()
    store.require_versioning(bucket)
    expected_keys = {
        parse_s3_uri(_raw_uri(str(row["split"]), str(row["video_id"])))[1]
        for row in source["sequences"]
    }
    expected_keys.add(parse_s3_uri(SOURCE_INVENTORY_URI)[1])
    observed_keys = {
        str(item["Key"]) for item in store.list_current(DEFAULT_CONFIG.raw_s3_prefix)
    }
    unexpected = observed_keys - expected_keys
    if unexpected:
        preview = sorted(unexpected)[:10]
        raise SystemExit(
            f"canonical Raw prefix contains {len(unexpected)} unexpected current keys: {preview}"
        )
    if any(not key.startswith(prefix) for key in expected_keys):
        raise AssertionError("Task 254 Raw key escaped the canonical prefix")
    resume_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume_from is not None:
        resume = json.loads(args.resume_from.read_text(encoding="utf-8"))
        resume_by_key = {
            (str(row["split"]), str(row["video_id"])): row
            for row in resume.get("sequences", [])
            if _is_enriched(row)
        }
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _stage_one,
                row,
                resume_row=resume_by_key.get((str(row["split"]), str(row["video_id"]))),
                work_root=args.work_root,
                store=store,
            ): row
            for row in source["sequences"]
        }
        for completed, future in enumerate(as_completed(futures), 1):
            source_row = futures[future]
            try:
                rows.append(future.result())
            except Exception as error:  # noqa: BLE001 -- stage audit records all failures.
                failures.append(
                    {
                        "split": str(source_row["split"]),
                        "video_id": str(source_row["video_id"]),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
            if completed % 10 == 0 or completed == len(futures):
                _write_json_atomic(
                    args.output_inventory,
                    {
                        "schema": "task254-raw-stage-checkpoint/1",
                        "source_inventory_digest": source["inventory_digest"],
                        "requested_sequence_count": source["sequence_count"],
                        "successful_sequence_count": len(rows),
                        "failure_count": len(failures),
                        "sequences": rows,
                        "failures": failures,
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "completed": completed,
                            "total": len(futures),
                            "failures": len(failures),
                            "elapsed_s": round(time.monotonic() - started, 1),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    if failures:
        return 1
    inventory = build_inventory(rows, complete_population=True)
    _write_json_atomic(args.output_inventory, inventory)
    load_inventory(
        args.output_inventory, require_complete=True, require_raw_identity=True
    )
    existing_inventory = store.current_identity(SOURCE_INVENTORY_URI)
    if existing_inventory is None:
        inventory_identity = store.put_file_no_overwrite(
            args.output_inventory,
            uri=SOURCE_INVENTORY_URI,
            content_type="application/json",
            metadata={"task-id": "Task_254", "record-type": "source-inventory"},
        )
    else:
        if (
            existing_inventory.bytes != args.output_inventory.stat().st_size
            or existing_inventory.sha256 != sha256_file(args.output_inventory)
        ):
            raise FileExistsError(
                "existing canonical Raw source inventory differs; refusing overwrite"
            )
        inventory_identity = existing_inventory
    inventory_readback = args.work_root / "_SOURCE_INVENTORY.readback.json"
    store.download_version(
        uri=inventory_identity.uri,
        version_id=inventory_identity.version_id,
        destination=inventory_readback,
        expected_bytes=inventory_identity.bytes,
        expected_sha256=inventory_identity.sha256,
    )
    _write_json_atomic(
        args.receipt_output,
        {
            "schema": "task254-raw-stage-receipt/1",
            "source_inventory_digest": source["inventory_digest"],
            "candidate_inventory_digest": inventory["inventory_digest"],
            "raw_archive_object_count": inventory["sequence_count"],
            "raw_archive_bytes": sum(
                int(row["source_archive"]["bytes"])
                for row in inventory["sequences"]
            ),
            "source_object_count": inventory["sequence_count"] + 1,
            "source_total_bytes": sum(
                int(row["source_archive"]["bytes"])
                for row in inventory["sequences"]
            )
            + inventory_identity.bytes,
            "candidate_inventory_object": inventory_identity.metadata_dict(),
            "complete_get_readback_verified": True,
        },
    )
    inventory_readback.unlink()
    print(
        json.dumps(
            {
                "event": "complete",
                "sequence_count": inventory["sequence_count"],
                "candidate_count": inventory["candidate_count"],
                "inventory_digest": inventory["inventory_digest"],
                "output": str(args.output_inventory),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
