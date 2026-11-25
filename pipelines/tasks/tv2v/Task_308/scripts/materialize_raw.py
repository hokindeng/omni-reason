#!/usr/bin/env python3
"""Verify and atomically extract the immutable official RepCount-A archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path


OFFICIAL_BYTES = 9_465_215_262
OFFICIAL_SHA256 = "d3bee69bad9b1bc428eb2ea9fe6a7e468d1f51da21dbc6839bd02bb580d1552e"
OFFICIAL_FILES = 1_057
OFFICIAL_VIDEOS = 1_041


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_tree(root: Path) -> dict[str, int]:
    if not root.is_dir():
        raise ValueError(f"Materialized RepCountA root is missing: {root}")
    files = [path for path in root.rglob("*") if path.is_file()]
    videos = [path for path in files if path.suffix.casefold() == ".mp4"]
    if len(files) != OFFICIAL_FILES or len(videos) != OFFICIAL_VIDEOS:
        raise ValueError(
            f"Materialized inventory differs: files={len(files)}, videos={len(videos)}"
        )
    for split in ("train", "valid", "test"):
        if not (root / "annotation" / f"{split}.csv").is_file():
            raise ValueError(f"Missing official {split}.csv")
        if not (root / "video" / split).is_dir():
            raise ValueError(f"Missing official video/{split}")
    return {"files": len(files), "videos": len(videos)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination-parent", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    destination_parent = args.destination_parent.resolve()
    if archive.stat().st_size != OFFICIAL_BYTES:
        raise ValueError("Official archive byte count differs")
    digest = sha256_file(archive)
    if digest != OFFICIAL_SHA256:
        raise ValueError("Official archive SHA-256 differs")
    destination = destination_parent / "RepCountA"
    if destination.exists():
        inventory = verify_tree(destination)
        print(
            json.dumps(
                {
                    "status": "SKIPPED_EXACT",
                    "archive_bytes": OFFICIAL_BYTES,
                    "archive_sha256": digest,
                    **inventory,
                },
                sort_keys=True,
            )
        )
        return 0
    destination_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".task308-materialize-",
        dir=destination_parent,
    ) as temporary:
        stage = Path(temporary)
        with tarfile.open(archive, "r:gz") as bundle:
            members = bundle.getmembers()
            for member in members:
                relative = Path(member.name)
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or member.issym()
                    or member.islnk()
                    or member.isdev()
                ):
                    raise ValueError(f"Unsafe archive member: {member.name}")
            bundle.extractall(stage, members=members)
        publisher_root = stage / "LLSP"
        inventory = verify_tree(publisher_root)
        os.rename(publisher_root, destination)
    print(
        json.dumps(
            {
                "status": "CREATED",
                "archive_bytes": OFFICIAL_BYTES,
                "archive_sha256": digest,
                "publisher_archive_root": "LLSP",
                "materialized_root": "RepCountA",
                **inventory,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, tarfile.TarError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
