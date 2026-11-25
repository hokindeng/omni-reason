#!/usr/bin/env python3
"""Stream one official GigaHands RGB tarball into an auditable member census."""

import argparse
import hashlib
import json
import os
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path


class HashingReader:
    """Hash and count compressed bytes as tarfile consumes an HTTP response."""

    def __init__(self, response):
        self.response = response
        self.sha256 = hashlib.sha256()
        self.byte_count = 0

    def read(self, size=-1):
        chunk = self.response.read(size)
        if chunk:
            self.sha256.update(chunk)
            self.byte_count += len(chunk)
        return chunk


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-index", type=int, required=True, choices=range(10))
    parser.add_argument("--url", required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def scan(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"multiview_rgb_vids{args.archive_index}"
    final_members = args.output_dir / f"{stem}.members.tsv"
    partial_members = args.output_dir / f".{stem}.members.tsv.partial"
    final_summary = args.output_dir / f"{stem}.summary.json"
    partial_summary = args.output_dir / f".{stem}.summary.json.partial"
    if final_members.exists() or final_summary.exists():
        raise FileExistsError(f"refusing to overwrite completed census for {stem}")
    request = urllib.request.Request(args.url, headers={"User-Agent": "Task316-census/1"})
    started = time.time()
    suffix_counts = Counter()
    suffix_bytes = Counter()
    type_counts = Counter()
    session_counts = Counter()
    camera_counts = Counter()
    member_count = 0
    member_payload_bytes = 0

    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"unexpected HTTP status {response.status}")
        content_type = response.headers.get("Content-Type", "")
        if "gzip" not in content_type.lower():
            raise RuntimeError(f"unexpected Content-Type {content_type!r}")
        header_length = response.headers.get("Content-Length")
        if header_length is not None and int(header_length) != args.expected_bytes:
            raise RuntimeError(
                f"Content-Length {header_length} != expected {args.expected_bytes}"
            )
        reader = HashingReader(response)
        with partial_members.open("x", encoding="utf-8", newline="") as output:
            output.write("archive_index\tname\tsize\ttype\tmtime\n")
            with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                for member in archive:
                    name = member.name.removeprefix("./").rstrip("/")
                    member_type = (
                        "file" if member.isfile() else "dir" if member.isdir() else "other"
                    )
                    output.write(
                        f"{args.archive_index}\t{name}\t{member.size}\t"
                        f"{member_type}\t{int(member.mtime)}\n"
                    )
                    member_count += 1
                    member_payload_bytes += member.size
                    type_counts[member_type] += 1
                    if member.isfile():
                        suffix = Path(name).suffix.lower() or "<none>"
                        suffix_counts[suffix] += 1
                        suffix_bytes[suffix] += member.size
                    parts = name.split("/")
                    if parts and parts[0]:
                        session_counts[parts[0]] += 1
                    if len(parts) >= 2 and parts[1].startswith("brics-odroid-"):
                        camera_counts[parts[1]] += 1
            while reader.read(8 * 1024 * 1024):
                pass

    if reader.byte_count != args.expected_bytes:
        raise RuntimeError(
            f"observed {reader.byte_count} bytes != expected {args.expected_bytes}"
        )
    summary = {
        "schema": "task316-gigahands-rgb-archive-census/1",
        "archive_index": args.archive_index,
        "url": args.url,
        "expected_bytes": args.expected_bytes,
        "observed_bytes": reader.byte_count,
        "sha256": reader.sha256.hexdigest(),
        "member_count": member_count,
        "member_payload_bytes": member_payload_bytes,
        "type_counts": dict(sorted(type_counts.items())),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "suffix_bytes": dict(sorted(suffix_bytes.items())),
        "session_count": len(session_counts),
        "camera_count": len(camera_counts),
        "sessions": sorted(session_counts),
        "cameras": sorted(camera_counts),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    partial_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(partial_members, final_members)
    os.replace(partial_summary, final_summary)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    scan(parse_args())

