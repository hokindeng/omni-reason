#!/usr/bin/env python3
"""Freeze byte sizes and content hashes for the full Objaverse CC-BY census."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src import config
from src.assets import load_population

API_ROOT = "https://huggingface.co/api/datasets/allenai/objaverse/tree"


def _create_only_json(path: Path, value: Any) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"existing shard inventory differs: {path.name}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8", newline="")
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"concurrent shard inventory differs: {path.name}")
    finally:
        temporary.unlink(missing_ok=True)


def _read_page(url: str) -> tuple[list[dict[str, Any]], str | None]:
    while True:
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "tv2v-task450-inventory/2"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                rows = json.load(response)
                links = response.headers.get("Link", "")
            next_url = None
            for item in links.split(","):
                if 'rel="next"' in item:
                    next_url = item[item.index("<") + 1 : item.index(">")]
                    break
            return rows, next_url
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            retry_after = exc.headers.get("Retry-After")
            delay = min(30, max(5, int(retry_after or 15)))
            time.sleep(delay)
        except (
            http.client.IncompleteRead,
            TimeoutError,
            urllib.error.URLError,
        ):
            time.sleep(5)


def _fetch_shard(
    shard_index: int,
    *,
    eligible_uids: set[str],
    work_root: Path,
) -> dict[str, Any]:
    shard_name = f"000-{shard_index:03d}"
    destination = work_root / f"{shard_name}.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if (
            existing.get("schema") != "task450-asset-byte-shard/1"
            or existing.get("dataset_revision") != config.DATASET_REVISION
            or existing.get("source_shard") != shard_name
        ):
            raise ValueError(f"existing shard inventory is invalid: {shard_name}")
        print(f"RESUMED {shard_name} {existing['record_count']}", flush=True)
        return existing

    encoded_path = urllib.parse.quote(f"glbs/{shard_name}", safe="")
    query = urllib.parse.urlencode(
        {"expand": "false", "recursive": "false", "limit": 1000}
    )
    url = f"{API_ROOT}/{config.DATASET_REVISION}/{encoded_path}?{query}"
    records = []
    while url is not None:
        page, url = _read_page(url)
        for item in page:
            path = item.get("path")
            if item.get("type") != "file" or not str(path).endswith(".glb"):
                continue
            uid = Path(path).stem
            if uid not in eligible_uids:
                continue
            size = item.get("size")
            lfs = item.get("lfs") or {}
            sha256 = lfs.get("oid")
            if not isinstance(size, int) or size <= 0:
                raise ValueError(f"invalid byte count from Hub API: {path}")
            if not isinstance(sha256, str) or len(sha256) != 64:
                raise ValueError(f"missing LFS SHA-256 from Hub API: {path}")
            records.append(
                OrderedDict(
                    [
                        ("uid", uid),
                        ("object_path", path),
                        ("bytes", size),
                        ("sha256", sha256),
                    ]
                )
            )
    records.sort(key=lambda item: item["uid"].encode("utf-8"))
    result = OrderedDict(
        [
            ("schema", "task450-asset-byte-shard/1"),
            ("dataset_revision", config.DATASET_REVISION),
            ("source_shard", shard_name),
            ("record_count", len(records)),
            ("payload_bytes", sum(item["bytes"] for item in records)),
            ("records", records),
        ]
    )
    _create_only_json(destination, result)
    print(f"INVENTORIED {shard_name} {len(records)}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-output")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be in 1..8")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite asset inventory: {output}")
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    population = load_population(str(Path(args.source_root).resolve()))
    eligible = {record.uid for record in population}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_index = {
            executor.submit(
                _fetch_shard,
                index,
                eligible_uids=eligible,
                work_root=work_root,
            ): index
            for index in range(160)
        }
        indexed_shards = {}
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            indexed_shards[index] = future.result()
        shards = [indexed_shards[index] for index in range(160)]

    records = [record for shard in shards for record in shard["records"]]
    records.sort(key=lambda item: item["uid"].encode("utf-8"))
    if len(records) != config.EXPECTED_FULL_SAMPLES:
        raise ValueError("asset-byte inventory does not cover the full census")
    if len({record["uid"] for record in records}) != len(records):
        raise ValueError("asset-byte inventory contains duplicate UIDs")
    digest = hashlib.sha256()
    for expected, record in zip(population, records, strict=True):
        if (
            expected.uid != record["uid"]
            or expected.object_path != record["object_path"]
        ):
            raise ValueError("asset-byte inventory differs from census ordering")
        digest.update(
            f"{record['uid']}\t{record['object_path']}\t{record['bytes']}\t"
            f"{record['sha256']}\n".encode()
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        output.open("xb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped,
    ):
        zipped.write(
            (
                "uid\tobject_path\tbytes\tsha256\n"
                + "".join(
                    f"{record['uid']}\t{record['object_path']}\t"
                    f"{record['bytes']}\t{record['sha256']}\n"
                    for record in records
                )
            ).encode()
        )
    report = OrderedDict(
        [
            ("schema", "task450-asset-byte-inventory/1"),
            ("dataset_revision", config.DATASET_REVISION),
            ("record_count", len(records)),
            ("payload_bytes", sum(record["bytes"] for record in records)),
            ("logical_sha256_tsv_lf", digest.hexdigest()),
            ("compressed_bytes", output.stat().st_size),
            ("compressed_sha256", hashlib.sha256(output.read_bytes()).hexdigest()),
        ]
    )
    if args.report_output:
        report_output = Path(args.report_output)
        _create_only_json(report_output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
