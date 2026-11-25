#!/usr/bin/env python3
"""Build a strict, create-only Task 431 Gate A source census."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import build_source_census, load_video_inventory  # noqa: E402
from src.pipeline.stable_fs import open_stable_directory  # noqa: E402


def _inode_identity(value: os.stat_result) -> tuple[int, int]:
    return value.st_dev, value.st_ino


def _entry_stat(parent_descriptor: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _read_descriptor(descriptor: int) -> bytes:
    chunks: list[bytes] = []
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        offset += len(chunk)


def _write_descriptor(descriptor: int, value: bytes) -> None:
    offset = 0
    while offset < len(value):
        written = os.write(descriptor, value[offset:])
        if written <= 0:
            raise OSError("short write while writing census output")
        offset += written


def _write_create_only(path: Path, value: dict) -> None:
    path = Path(path)
    if ".." in path.parts or path.name in {"", ".", ".."}:
        raise ValueError(f"unsafe census output path: {path}")
    encoded = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with open_stable_directory(path.parent, "census output") as parent:
        if _entry_stat(parent.descriptor, path.name) is not None:
            raise FileExistsError(
                "refusing to overwrite existing census entry: "
                f"{parent.canonical_path / path.name}"
            )
        flags = (
            os.O_RDWR
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            descriptor = os.open(
                path.name,
                flags,
                0o600,
                dir_fd=parent.descriptor,
            )
        except FileExistsError as error:
            raise FileExistsError(
                "refusing to overwrite concurrently created census entry: "
                f"{parent.canonical_path / path.name}"
            ) from error
        try:
            identity = _inode_identity(os.fstat(descriptor))
            _write_descriptor(descriptor, encoded)
            os.fsync(descriptor)
            written = os.fstat(descriptor)
            if (
                not stat.S_ISREG(written.st_mode)
                or _inode_identity(written) != identity
                or written.st_size != len(encoded)
                or _read_descriptor(descriptor) != encoded
            ):
                raise ValueError("census output failed exact descriptor readback")
            parent.assert_path_identity()
            os.fsync(parent.descriptor)
            current = _entry_stat(parent.descriptor, path.name)
            if (
                current is None
                or not stat.S_ISREG(current.st_mode)
                or _inode_identity(current) != identity
            ):
                raise ValueError("census output entry changed during verification")
            parent.assert_path_identity()
        finally:
            os.close(descriptor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaze-archive", type=Path, required=True)
    parser.add_argument("--video-links", type=Path, required=True)
    parser.add_argument("--video-inventory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inventory = (
        load_video_inventory(args.video_inventory) if args.video_inventory else None
    )
    result = build_source_census(
        gaze_archive=args.gaze_archive,
        video_links=args.video_links,
        video_inventory=inventory,
    )
    if args.output is None:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _write_create_only(args.output, result)
        print(json.dumps({
            "status": result["status"],
            "output": str(args.output),
            "census_sha256": result["census_sha256"],
            "eligible_candidates": result["aggregate"]["eligible_candidates"],
        }, indent=2))


if __name__ == "__main__":
    main()
