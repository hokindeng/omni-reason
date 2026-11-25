#!/usr/bin/env python3
"""Stream one official tar.gz into a hashed, atomic member census."""

import argparse
import csv
import hashlib
import json
import os
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path


SCHEMA = "task316-gigahands-generic-archive-census/1"
CHUNK_SIZE = 8 * 1024 * 1024


class HashingReader:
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


def scan(args):
    if args.expected_bytes <= 0:
        raise ValueError("expected byte count must be positive")
    if len(args.expected_sha256) != 64:
        raise ValueError("expected SHA-256 must contain 64 hex characters")
    try:
        int(args.expected_sha256, 16)
    except ValueError as exc:
        raise ValueError("expected SHA-256 is not hexadecimal") from exc

    output_dir = args.output_dir.resolve()
    staging = output_dir.with_name(f".{output_dir.name}.partial")
    if output_dir.exists() or staging.exists():
        raise FileExistsError(f"refusing to overwrite archive census: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(mode=0o700)
    members_path = staging / "members.tsv"
    partial_summary = staging / ".summary.json.partial"
    summary_path = staging / "summary.json"

    request = urllib.request.Request(
        args.url, headers={"User-Agent": "Task316-generic-census/1"}
    )
    started = time.time()
    last_progress = started
    member_count = 0
    file_count = 0
    payload_bytes = 0
    type_counts = Counter()
    suffix_counts = Counter()
    seen_files = set()
    duplicate_files = []
    with urllib.request.urlopen(request, timeout=args.timeout_seconds) as response:
        status = getattr(response, "status", None)
        if status not in (None, 200):
            raise RuntimeError(f"unexpected HTTP status {status}")
        header_length = response.headers.get("Content-Length")
        if header_length is not None and int(header_length) != args.expected_bytes:
            raise RuntimeError(
                f"Content-Length {header_length} != expected {args.expected_bytes}"
            )
        reader = HashingReader(response)
        with members_path.open("x", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, delimiter="\t", lineterminator="\n")
            writer.writerow(["name", "size", "type", "mtime"])
            with tarfile.open(fileobj=reader, mode="r|gz") as archive:
                for member in archive:
                    name = member.name.removeprefix("./").rstrip("/")
                    member_type = (
                        "file" if member.isfile() else "dir" if member.isdir() else "other"
                    )
                    writer.writerow([name, member.size, member_type, int(member.mtime)])
                    member_count += 1
                    payload_bytes += member.size
                    type_counts[member_type] += 1
                    if member.isfile():
                        file_count += 1
                        suffix_counts[Path(name).suffix.lower() or "<none>"] += 1
                        if name in seen_files:
                            duplicate_files.append(name)
                        seen_files.add(name)
                    now = time.time()
                    if now - last_progress >= args.progress_interval_seconds:
                        print(
                            json.dumps(
                                {
                                    "member_count": member_count,
                                    "file_count": file_count,
                                    "compressed_bytes_seen": reader.byte_count,
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
                        last_progress = now
            while reader.read(CHUNK_SIZE):
                pass

    observed_sha256 = reader.sha256.hexdigest()
    if reader.byte_count != args.expected_bytes:
        raise ValueError(
            f"compressed byte count {reader.byte_count} != expected {args.expected_bytes}"
        )
    if observed_sha256 != args.expected_sha256.lower():
        raise ValueError("compressed archive SHA-256 mismatch")
    summary = {
        "schema": SCHEMA,
        "label": args.label,
        "url": args.url,
        "expected_bytes": args.expected_bytes,
        "observed_bytes": reader.byte_count,
        "expected_sha256": args.expected_sha256.lower(),
        "observed_sha256": observed_sha256,
        "member_count": member_count,
        "file_count": file_count,
        "member_payload_bytes": payload_bytes,
        "type_counts": dict(sorted(type_counts.items())),
        "suffix_counts": dict(sorted(suffix_counts.items())),
        "duplicate_file_count": len(duplicate_files),
        "duplicate_files_first_100": duplicate_files[:100],
        "elapsed_seconds": round(time.time() - started, 3),
    }
    partial_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(partial_summary, summary_path)
    os.replace(staging, output_dir)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--progress-interval-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.timeout_seconds <= 0 or args.progress_interval_seconds <= 0:
        parser.error("timeout and progress interval must be positive")
    return args


if __name__ == "__main__":
    scan(parse_args())
