#!/usr/bin/env python3
"""Rebuild an HTTP object from two downloads using per-range byte consensus."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from download_range_verified import fetch


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def choose_with_consensus(
    url: str, start: int, end: int, first: bytes, second: bytes, max_samples: int
) -> tuple[bytes, dict[str, object]]:
    samples: dict[str, list[object]] = {}
    for label, data in (("first", first), ("second", second)):
        key = digest(data)
        entry = samples.setdefault(key, [0, data, []])
        entry[0] = int(entry[0]) + 1
        entry[2].append(label)
    for count, data, labels in samples.values():
        if count >= 2:
            return data, {"digest": digest(data), "samples": labels}
    for number in range(3, max_samples + 1):
        data, etag = fetch(url, start, end)
        key = digest(data)
        entry = samples.setdefault(key, [0, data, []])
        entry[0] = int(entry[0]) + 1
        entry[2].append(f"remote-{number}:{etag}")
        if int(entry[0]) >= 2:
            return entry[1], {"digest": key, "samples": entry[2]}
    raise RuntimeError(f"no byte consensus for range {start}-{end}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--chunk-mib", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=7)
    args = parser.parse_args()
    if (
        args.first.stat().st_size != args.size
        or args.second.stat().st_size != args.size
    ):
        raise RuntimeError("input size mismatch")
    chunk_size = args.chunk_mib * 1024 * 1024
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    disagreements: list[dict[str, object]] = []
    total = 0
    range_count = (args.size + chunk_size - 1) // chunk_size
    with (
        args.first.open("rb") as first,
        args.second.open("rb") as second,
        args.output.open("xb") as output,
    ):
        for index in range(range_count):
            start = index * chunk_size
            end = min(start + chunk_size, args.size) - 1
            one = first.read(end - start + 1)
            two = second.read(end - start + 1)
            chosen, decision = choose_with_consensus(
                args.url, start, end, one, two, args.max_samples
            )
            if one != two:
                disagreements.append(
                    {"index": index, "start": start, "end": end, **decision}
                )
            output.write(chosen)
            md5.update(chosen)
            sha256.update(chosen)
            total += len(chosen)
            if (index + 1) % 8 == 0 or index + 1 == range_count:
                print(
                    json.dumps(
                        {
                            "completed_ranges": index + 1,
                            "total_ranges": range_count,
                            "bytes": total,
                            "disagreements": len(disagreements),
                        }
                    ),
                    flush=True,
                )
    counts = collections.Counter(tuple(item["samples"]) for item in disagreements)
    print(
        json.dumps(
            {
                "path": str(args.output),
                "size": total,
                "md5": md5.hexdigest(),
                "sha256": sha256.hexdigest(),
                "range_count": range_count,
                "disagreement_count": len(disagreements),
                "decision_patterns": {
                    " | ".join(key): value for key, value in counts.items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
