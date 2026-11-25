#!/usr/bin/env python3
"""Safely extract only SA-V train MP4 and manual JSON members."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import BinaryIO

TRAIN_MEMBER = re.compile(r"^sav_[0-9]+(?:\.mp4|_manual\.json)$")


def sha256_stream(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return sha256_stream(handle)


def parse_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 2 and re.fullmatch(r"[0-9a-f]{64}", fields[0]):
            checksums[Path(fields[1].lstrip("*")).name] = fields[0]
    if not checksums:
        raise ValueError(f"no SHA-256 entries in {path}")
    return checksums


def extract_archive(
    archive: Path,
    destination: Path,
    expected_sha256: str,
    *,
    manual_inventory_only: bool,
    selected_video_ids: frozenset[str],
) -> dict[str, object]:
    observed_archive_sha256 = sha256_file(archive)
    if observed_archive_sha256 != expected_sha256:
        raise ValueError(f"archive SHA-256 mismatch: {archive.name}")
    shard_root = destination / archive.name.removesuffix(".tar")
    shard_root.mkdir(parents=True, exist_ok=True)
    written = 0
    verified_existing = 0
    ignored_auto = 0
    ignored_other = 0
    extracted_bytes = 0
    with tarfile.open(archive, mode="r:") as tar:
        for member in tar:
            basename = Path(member.name).name
            if basename.endswith("_auto.json"):
                ignored_auto += 1
                continue
            if not TRAIN_MEMBER.fullmatch(basename):
                ignored_other += 1
                continue
            video_id = basename.removesuffix("_manual.json").removesuffix(".mp4")
            if basename.endswith(".mp4") and (
                manual_inventory_only
                or (selected_video_ids and video_id not in selected_video_ids)
            ):
                ignored_other += 1
                continue
            if not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise ValueError(f"unsafe/non-file selected tar member: {member.name}")
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"could not read tar member: {member.name}")
            target = shard_root / basename
            extracted_bytes += member.size
            if target.exists():
                existing_sha256 = sha256_file(target)
                member_sha256 = sha256_stream(source)
                if target.stat().st_size != member.size or existing_sha256 != member_sha256:
                    raise FileExistsError(f"refusing differing existing file: {target}")
                verified_existing += 1
                continue
            temporary_fd, temporary_name = tempfile.mkstemp(
                prefix=f".{basename}.", dir=shard_root
            )
            try:
                with os.fdopen(temporary_fd, "wb") as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
                temporary = Path(temporary_name)
                if temporary.stat().st_size != member.size:
                    raise ValueError(f"short extracted member: {member.name}")
                os.rename(temporary, target)
                written += 1
            except Exception:
                Path(temporary_name).unlink(missing_ok=True)
                raise
    return {
        "archive": archive.name,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": observed_archive_sha256,
        "written_files": written,
        "verified_existing_files": verified_existing,
        "ignored_auto_json_members": ignored_auto,
        "ignored_other_members": ignored_other,
        "manual_inventory_only": manual_inventory_only,
        "selected_video_ids": sorted(selected_video_ids),
        "selected_extracted_bytes": extracted_bytes,
        "destination": str(shard_root),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--sha256-checksums", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--manual-inventory-only", action="store_true")
    parser.add_argument(
        "--video-id",
        action="append",
        default=[],
        help="Extract every manual JSON plus MP4 only for this repeated video ID.",
    )
    args = parser.parse_args()
    if args.manual_inventory_only and args.video_id:
        parser.error("--manual-inventory-only and --video-id are mutually exclusive")
    selected_video_ids = frozenset(args.video_id)
    if len(selected_video_ids) != len(args.video_id):
        parser.error("--video-id values must be unique")
    checksums = parse_checksums(args.sha256_checksums)
    results = []
    for archive in args.archive:
        expected = checksums.get(archive.name)
        if expected is None:
            raise ValueError(f"archive absent from checksum manifest: {archive.name}")
        results.append(
            extract_archive(
                archive,
                args.raw_root,
                expected,
                manual_inventory_only=args.manual_inventory_only,
                selected_video_ids=selected_video_ids,
            )
        )
    manual_files = sorted(args.raw_root.rglob("*_manual.json"))
    video_files = sorted(args.raw_root.rglob("*.mp4"))
    expected_video_count = (
        0
        if args.manual_inventory_only
        else len(selected_video_ids) if selected_video_ids else len(manual_files)
    )
    if len(video_files) != expected_video_count:
        raise ValueError(
            f"video extraction count mismatch: {len(video_files)} != "
            f"{expected_video_count}"
        )
    payload = {
        "schema": "task285-raw-preparation/1",
        "status": "PASS",
        "manual_only_policy": "Only *_manual.json was selected; *_auto.json was never opened or extracted.",
        "archive_count": len(results),
        "manual_json_count": len(manual_files),
        "video_count": len(video_files),
        "manual_inventory_only": args.manual_inventory_only,
        "selected_video_ids": sorted(selected_video_ids),
        "archives": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, tarfile.TarError, ValueError) as error:
        print(f"ERROR: {error}")
        raise SystemExit(2) from None
