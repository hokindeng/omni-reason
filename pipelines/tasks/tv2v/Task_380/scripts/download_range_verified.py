#!/usr/bin/env python3
"""Download an HTTP object in validated ranges while hashing ordered bytes."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import requests


def fetch(
    url: str, start: int, end: int, attempts: int = 8
) -> tuple[bytes, str | None]:
    expected = end - start + 1
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                allow_redirects=True,
                timeout=(30, 300),
            )
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError(
                    f"range request returned HTTP {response.status_code}"
                )
            expected_range = f"bytes {start}-{end}/"
            actual_range = response.headers.get("Content-Range", "")
            if not actual_range.startswith(expected_range):
                raise RuntimeError(f"unexpected Content-Range: {actual_range}")
            if len(response.content) != expected:
                raise RuntimeError(
                    f"range length {len(response.content)} != {expected}"
                )
            return response.content, response.headers.get("ETag")
        except (requests.RequestException, RuntimeError):
            if attempt == attempts:
                raise
            time.sleep(min(2**attempt, 30))
    raise AssertionError("unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=256)
    args = parser.parse_args()
    chunk_size = args.chunk_mib * 1024 * 1024
    ranges = [
        (start, min(start + chunk_size, args.size) - 1)
        for start in range(0, args.size, chunk_size)
    ]
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    etags: set[str] = set()
    total = 0
    with (
        args.output.open("xb") as output,
        concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        pending: deque[concurrent.futures.Future[tuple[bytes, str | None]]] = deque()
        iterator = iter(ranges)
        for start, end in list(ranges[: args.workers]):
            pending.append(pool.submit(fetch, args.url, start, end))
            next(iterator)
        index = 0
        while pending:
            future = pending.popleft()
            data, etag = future.result()
            output.write(data)
            md5.update(data)
            sha256.update(data)
            total += len(data)
            index += 1
            if etag:
                etags.add(etag.strip('"'))
            if index % 8 == 0 or index == len(ranges):
                print(
                    json.dumps(
                        {
                            "completed_ranges": index,
                            "total_ranges": len(ranges),
                            "bytes": total,
                        }
                    ),
                    flush=True,
                )
            try:
                start, end = next(iterator)
            except StopIteration:
                continue
            pending.append(pool.submit(fetch, args.url, start, end))
    if total != args.size:
        raise RuntimeError(f"downloaded {total} bytes; expected {args.size}")
    print(
        json.dumps(
            {
                "path": str(args.output),
                "size": total,
                "md5": md5.hexdigest(),
                "sha256": sha256.hexdigest(),
                "source_etags": sorted(etags),
                "range_count": len(ranges),
                "workers": args.workers,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
