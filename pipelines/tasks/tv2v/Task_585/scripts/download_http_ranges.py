#!/usr/bin/env python3
"""Resumable bounded-range downloader for large official LAIA packages."""

from __future__ import annotations

import argparse
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CHUNK_BYTES = 64 * 1024 * 1024


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "tv2v-task585/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def download_part(url: str, path: Path, start: int, end: int) -> None:
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return
    for attempt in range(10):
        temporary = path.with_suffix(".partial")
        if temporary.exists():
            temporary.unlink()
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "tv2v-task585/0.1",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as target:
                if response.status != 206:
                    raise ValueError(f"server ignored Range request: HTTP {response.status}")
                while True:
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            if temporary.stat().st_size != expected:
                raise ValueError("range response length differs")
            os.replace(temporary, path)
            return
        except Exception:
            if attempt == 9:
                raise
            time.sleep(min(2**attempt, 30))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    size = remote_size(args.url)
    if args.destination.exists():
        if args.destination.stat().st_size != size:
            raise ValueError("existing destination size differs")
        print(f"already complete: {args.destination}", flush=True)
        return 0
    part_root = args.destination.with_suffix(args.destination.suffix + ".parts")
    part_root.mkdir(parents=True, exist_ok=True)
    ranges = [
        (index, start, min(start + CHUNK_BYTES, size) - 1)
        for index, start in enumerate(range(0, size, CHUNK_BYTES))
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_part, args.url, part_root / f"{index:05d}.part", start, end): index
            for index, start, end in ranges
        }
        for future in as_completed(futures):
            future.result()
            print(f"completed range {futures[future] + 1}/{len(ranges)}", flush=True)
    temporary = args.destination.with_suffix(args.destination.suffix + ".assembling")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("xb") as target:
        for index, _, _ in ranges:
            with (part_root / f"{index:05d}.part").open("rb") as source:
                while True:
                    chunk = source.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
    if temporary.stat().st_size != size:
        raise ValueError("assembled destination size differs")
    os.replace(temporary, args.destination)
    print(f"completed {args.destination}: {size} bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

