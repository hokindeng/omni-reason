#!/usr/bin/env python3
"""Build the frozen Task_171 AIST++ refined-video source inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SOURCE_BASE = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M/"
SPLITS_SHA256 = "38e2d47c81d245fdc0d65b3897b83db1693eea377edc13b30270e4928f4073ad"
SPLIT_FILES = {
    "train": "splits/pose_train.txt",
    "validation": "splits/pose_val.txt",
    "test": "splits/pose_test.txt",
}
EXPECTED_SPLIT_COUNTS = {"train": 868, "validation": 70, "test": 470}
EXPECTED_RECORDS = 12_672
EXPECTED_AVAILABLE = 12_670
EXPECTED_MISSING = 2
EXPECTED_AVAILABLE_BYTES = 216_494_265_971
REQUEST_ATTEMPTS = 4


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inventory the exact AIST++ annotated refined-video subset"
    )
    parser.add_argument("--splits-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_items(splits_zip: Path) -> list[dict[str, str]]:
    if not splits_zip.is_file() or _sha256(splits_zip) != SPLITS_SHA256:
        raise ValueError("splits.zip is absent or differs from the pinned v1.0 asset")
    with zipfile.ZipFile(splits_zip) as archive:
        splits = {
            split: [
                line
                for line in archive.read(member).decode("utf-8").splitlines()
                if line
            ]
            for split, member in SPLIT_FILES.items()
        }
        all_sequences = [
            line
            for line in archive.read("splits/all.txt").decode("utf-8").splitlines()
            if line
        ]
    observed_counts = {split: len(sequences) for split, sequences in splits.items()}
    if observed_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"pose split counts differ: {observed_counts}")
    flattened = [sequence for split in SPLIT_FILES for sequence in splits[split]]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(all_sequences):
        raise ValueError("pose splits are not a disjoint and complete splits/all partition")

    items: list[dict[str, str]] = []
    for split in SPLIT_FILES:
        for sequence in sorted(splits[split]):
            for view_number in range(1, 10):
                view = f"c{view_number:02d}"
                video = sequence.replace("cAll", view) + ".mp4"
                items.append(
                    {
                        "split": split,
                        "sequence": sequence,
                        "view": view,
                        "video": video,
                        "source_url": SOURCE_BASE + video,
                    }
                )
    if len(items) != EXPECTED_RECORDS:
        raise ValueError(f"expected {EXPECTED_RECORDS} pair identities")
    return items


def _head(item: dict[str, str]) -> dict[str, Any]:
    last_error = ""
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            request = Request(
                item["source_url"],
                method="HEAD",
                headers={"User-Agent": "Task-171-AIST-Source-Audit/1"},
            )
            with urlopen(request, timeout=45) as response:
                headers = response.headers
                return {
                    **item,
                    "final_url": response.geturl(),
                    "http_status": response.status,
                    "bytes": int(headers.get("Content-Length", "0")),
                    "etag": headers.get("ETag", "").strip('"'),
                    "last_modified": headers.get("Last-Modified", ""),
                    "upstream_version_id": headers.get("x-amz-version-id", ""),
                }
        except HTTPError as error:
            if error.code == 404:
                return {
                    **item,
                    "final_url": error.geturl(),
                    "http_status": 404,
                    "bytes": 0,
                    "etag": "",
                    "last_modified": "",
                    "upstream_version_id": "",
                    "error": "HTTP 404",
                }
            last_error = f"HTTP {error.code}"
        except (URLError, OSError, TimeoutError) as error:
            last_error = f"{type(error).__name__}: {error}"
        if attempt < REQUEST_ATTEMPTS:
            time.sleep(attempt)
    return {
        **item,
        "final_url": "",
        "http_status": 0,
        "bytes": 0,
        "etag": "",
        "last_modified": "",
        "upstream_version_id": "",
        "error": last_error,
    }


def _write_same_or_fail(path: Path, payload: bytes) -> None:
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"refusing different output: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output collision: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


def main() -> None:
    args = _parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    items = _load_items(args.splits_zip.resolve())
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_head, item) for item in items]
        for index, future in enumerate(as_completed(futures), start=1):
            records.append(future.result())
            if index % 500 == 0 or index == len(futures):
                available = sum(record["http_status"] == 200 for record in records)
                print(
                    f"progress {index}/{len(futures)} "
                    f"available={available} non200={index - available}",
                    flush=True,
                )
    split_order = tuple(SPLIT_FILES)
    records.sort(
        key=lambda record: (
            split_order.index(record["split"]),
            record["sequence"],
            record["view"],
        )
    )
    available = [record for record in records if record["http_status"] == 200]
    missing = [record for record in records if record["http_status"] == 404]
    if len(available) != EXPECTED_AVAILABLE or len(missing) != EXPECTED_MISSING:
        raise ValueError(
            f"source availability drift: {len(available)} available, "
            f"{len(missing)} missing"
        )
    available_bytes = sum(int(record["bytes"]) for record in available)
    if available_bytes != EXPECTED_AVAILABLE_BYTES:
        raise ValueError(
            f"source byte-count drift: {available_bytes} != "
            f"{EXPECTED_AVAILABLE_BYTES}"
        )
    required_headers = ("etag", "last_modified", "upstream_version_id", "final_url")
    for record in available:
        if any(not record[field] for field in required_headers):
            raise ValueError(f"missing source identity header for {record['video']}")

    status_counts = {
        str(status): sum(record["http_status"] == status for record in records)
        for status in sorted({record["http_status"] for record in records})
    }
    result = {
        "schema": "task171-aist-refined-video-head-inventory/1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_base": SOURCE_BASE,
        "record_count": len(records),
        "available_count": len(available),
        "total_available_bytes": available_bytes,
        "status_counts": status_counts,
        "records": records,
    }
    payload = (
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        + b"\n"
    )
    _write_same_or_fail(args.output.resolve(), payload)
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "records"},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
