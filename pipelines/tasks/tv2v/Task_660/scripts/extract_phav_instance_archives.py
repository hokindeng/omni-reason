#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any


ARCHIVE = re.compile(r"^instancegt_([0-9]+)\.tar\.bz2$")
FRAME = re.compile(r"^instancegt_[0-9]+\.png$")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely extract pinned PHAV instance-segmentation archives"
    )
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def digest_stream(stream: Any) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def digest_file(path: Path) -> tuple[str, int]:
    with path.open("rb") as stream:
        return digest_stream(stream)


def safe_member_path(name: str, group_id: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Unsafe archive member path: {name}")
    if path.parts[0] != f"batch_{group_id}":
        raise ValueError(f"Archive member uses wrong group: {name}")
    if len(path.parts) < 4 or not FRAME.fullmatch(path.name):
        raise ValueError(f"Unexpected instance archive member: {name}")
    return path


def extract_archive(archive: Path, source_root: Path) -> dict[str, Any]:
    match = ARCHIVE.fullmatch(archive.name)
    if match is None:
        raise ValueError(f"Unexpected archive name: {archive}")
    group_id = match.group(1)
    created = 0
    resumed = 0
    extracted_bytes = 0
    with tarfile.open(archive, mode="r:bz2") as handle:
        for member in handle:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Links and special members are forbidden: {member.name}")
            relative = safe_member_path(member.name, group_id)
            target = source_root.joinpath(*relative.parts)
            payload = handle.extractfile(member)
            if payload is None:
                raise ValueError(f"Unable to read archive member: {member.name}")
            if target.exists():
                incoming_digest, incoming_size = digest_stream(payload)
                existing_digest, existing_size = digest_file(target)
                if (incoming_digest, incoming_size) != (
                    existing_digest,
                    existing_size,
                ):
                    raise FileExistsError(f"Refusing to overwrite different file: {target}")
                resumed += 1
                extracted_bytes += incoming_size
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            if temporary.exists():
                raise FileExistsError(f"Temporary extraction collision: {temporary}")
            try:
                with temporary.open("xb") as output:
                    shutil.copyfileobj(payload, output, length=1024 * 1024)
                if temporary.stat().st_size != member.size:
                    raise ValueError(f"Extracted size mismatch: {member.name}")
                temporary.replace(target)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
            created += 1
            extracted_bytes += member.size
    return {
        "archive": archive.name,
        "group_id": group_id,
        "created_files": created,
        "resumed_files": resumed,
        "extracted_bytes": extracted_bytes,
    }


def main() -> int:
    args = parse_args()
    archive_root = args.archive_root.resolve()
    source_root = args.source_root.resolve()
    report = args.report.resolve()
    archives = sorted(
        (
            path
            for path in archive_root.iterdir()
            if path.is_file() and ARCHIVE.fullmatch(path.name)
        ),
        key=lambda path: int(ARCHIVE.fullmatch(path.name).group(1)),  # type: ignore[union-attr]
    )
    if not archives:
        raise ValueError("No instancegt_*.tar.bz2 archives found")
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(extract_archive, archive, source_root): archive
            for archive in archives
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    document = {
        "schema": "task660-phav-instance-extraction/1",
        "archive_root": str(archive_root),
        "source_root": str(source_root),
        "archive_count": len(archives),
        "created_files": sum(item["created_files"] for item in results),
        "resumed_files": sum(item["resumed_files"] for item in results),
        "extracted_bytes": sum(item["extracted_bytes"] for item in results),
        "archives": sorted(results, key=lambda item: int(item["group_id"])),
    }
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists() and report.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"Refusing to overwrite different report: {report}")
    if not report.exists():
        report.write_text(payload, encoding="utf-8")
    print(json.dumps({"status": "PASS", **document}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, FileNotFoundError, OSError, ValueError) as error:
        print(f"ERROR: {error}")
        raise SystemExit(2) from None
