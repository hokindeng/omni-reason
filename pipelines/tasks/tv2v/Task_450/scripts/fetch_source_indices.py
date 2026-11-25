#!/usr/bin/env python3
"""Fetch and verify the frozen Objaverse index bundle from Hugging Face."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
CENSUS_PATH = TASK_ROOT / "source_census.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify(path: Path, record: dict[str, Any]) -> None:
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"source-index byte count mismatch: {record['path']}")
    if _sha256_file(path) != record["sha256"]:
        raise ValueError(f"source-index SHA-256 mismatch: {record['path']}")


def _download(url: str, destination: Path, record: dict[str, Any]) -> None:
    last_mismatch = ""
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "tv2v-task450-source-fetch/1"},
            )
            with (
                urllib.request.urlopen(request, timeout=120) as response,
                destination.open("xb") as output,
            ):
                digest = hashlib.sha256()
                observed_bytes = 0
                while block := response.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
                    observed_bytes += len(block)
            observed_sha256 = digest.hexdigest()
            if (
                observed_bytes == record["bytes"]
                and observed_sha256 == record["sha256"]
            ):
                return
            last_mismatch = (
                f"expected {record['bytes']} bytes/{record['sha256']}, observed "
                f"{observed_bytes} bytes/{observed_sha256}"
            )
            destination.unlink(missing_ok=True)
        except (TimeoutError, urllib.error.URLError):
            destination.unlink(missing_ok=True)
            if attempt == 4:
                raise
        if attempt < 4:
            time.sleep(5 * (attempt + 1))
    raise ValueError(f"source-index identity mismatch: {last_mismatch}")


def _fetch_one(
    source_root: Path,
    revision: str,
    record: dict[str, Any],
) -> str:
    destination = source_root / Path(record["path"])
    if destination.exists():
        _verify(destination, record)
        return f"RESUMED {record['path']}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded_path = urllib.parse.quote(record["path"], safe="/")
    url = (
        "https://huggingface.co/datasets/allenai/objaverse/resolve/"
        f"{revision}/{encoded_path}"
    )
    temporary_root = Path(
        tempfile.mkdtemp(prefix=".t450-source-fetch-", dir=source_root)
    )
    temporary = temporary_root / "index.gz"
    try:
        _download(url, temporary, record)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            _verify(destination, record)
        return f"FETCHED {record['path']}"
    finally:
        temporary.unlink(missing_ok=True)
        temporary_root.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be in 1..32")

    census = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
    if census.get("schema") != "task450-objaverse-cc-by-census/2":
        raise ValueError("unexpected source census schema")
    revision = census.get("dataset_revision")
    if not isinstance(revision, str) or len(revision) != 40:
        raise ValueError("invalid frozen dataset revision")
    records = [census["object_paths"], *census["metadata_shards"]]
    if len(records) != 161:
        raise ValueError("source census must bind exactly 161 index files")

    source_root = Path(args.source_root).resolve()
    source_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        messages = executor.map(
            lambda record: _fetch_one(source_root, revision, record), records
        )
        for message in messages:
            print(message, flush=True)
    print(f"PASS {len(records)} source-index files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
