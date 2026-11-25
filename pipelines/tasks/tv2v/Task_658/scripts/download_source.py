#!/usr/bin/env python3
"""Plan or download the six pinned SA-V train shards from an official TSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import SOURCE_SHARDS
from src.pipeline.source import PipelineError, sha256_file, write_json


def _links(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        if rows.fieldnames != ["file_name", "cdn_link"]:
            raise PipelineError("download manifest header must be file_name<TAB>cdn_link")
        result: dict[str, str] = {}
        for row in rows:
            name = row["file_name"]
            url = row["cdn_link"]
            if name in result:
                raise PipelineError(f"duplicate download-manifest filename: {name}")
            if urllib.parse.urlparse(url).scheme != "https":
                raise PipelineError(f"download URL is not HTTPS: {name}")
            result[name] = url
    missing = [item.name for item in SOURCE_SHARDS if item.name not in result]
    if missing:
        raise PipelineError(f"download manifest is missing pinned shards: {missing}")
    return result


def _download(url: str, destination: Path, expected_size: int, expected_sha256: str) -> int:
    partial = destination.with_name(f".{destination.name}.partial")
    if partial.exists():
        raise PipelineError(f"partial download already exists: {partial}")
    digest = hashlib.sha256()
    size = 0
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "task-658-source/0.1"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("xb") as output:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size != expected_size or digest.hexdigest() != expected_sha256:
            raise PipelineError(f"downloaded identity differs for {destination.name}")
        if destination.exists():
            raise PipelineError(f"destination appeared during download: {destination}")
        os.replace(partial, destination)
        return size
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument(
        "--shard",
        action="append",
        default=[],
        help="optional pinned shard name; repeat to download a bounded subset",
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    try:
        links = _links(args.download_manifest)
        requested = set(args.shard)
        known = {item.name for item in SOURCE_SHARDS}
        if requested - known:
            raise PipelineError(
                f"unknown pinned shard names: {sorted(requested - known)}"
            )
        shards = [
            item for item in SOURCE_SHARDS if not requested or item.name in requested
        ]
        plan = {
            "schema_version": "task-658-source-download/1",
            "mode": "apply" if args.apply else "plan",
            "destination": str(args.raw_root),
            "object_count": len(shards),
            "total_bytes": sum(item.size_bytes for item in shards),
            "objects": [],
        }
        if args.apply:
            args.raw_root.mkdir(parents=True, exist_ok=True)
        for item in shards:
            destination = args.raw_root / item.name
            state = "would-download"
            if destination.exists():
                if (
                    destination.is_file()
                    and destination.stat().st_size == item.size_bytes
                    and sha256_file(destination) == item.sha256
                ):
                    state = "verified-existing"
                else:
                    raise PipelineError(f"refusing to overwrite differing source: {destination}")
            elif args.apply:
                _download(links[item.name], destination, item.size_bytes, item.sha256)
                state = "downloaded"
            plan["objects"].append(
                {
                    "name": item.name,
                    "size_bytes": item.size_bytes,
                    "sha256": item.sha256,
                    "status": state,
                }
            )
        if args.receipt is not None:
            write_json(args.receipt, plan)
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
