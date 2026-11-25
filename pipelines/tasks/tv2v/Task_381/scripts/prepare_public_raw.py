#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceFile:
    name: str
    url: str
    size: int
    sha256: str


SOURCES = (
    SourceFile(
        "JHMDB_video.zip",
        "https://files.is.tue.mpg.de/jhmdb/JHMDB_video.zip",
        185_602_053,
        "ba7dcd737ecc1d75a9359e079e5d7c081ebc923b53f50d104a957ba72910ff83",
    ),
    SourceFile(
        "puppet_mask.zip",
        "https://files.is.tue.mpg.de/jhmdb/puppet_mask.zip",
        18_692_117,
        "156e9921ca38503bcc8af56b15cebb3dcf878f037265d8df93564c974bf4e36b",
    ),
    SourceFile(
        "jhmdb_annotation.txt",
        "https://kgavrilyuk.github.io/actor_action/jhmdb_annotation.txt",
        76_238,
        "e7e5e8625b826d7823c90e8ea0297dbe8342a567e6c9c4529b8d0a9c18580999",
    ),
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify(path: Path, source: SourceFile) -> None:
    if path.stat().st_size != source.size or digest(path) != source.sha256:
        raise ValueError(f"source verification failed: {path}")


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"unsafe zip member: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists():
                if target.stat().st_size != member.file_size:
                    raise FileExistsError(f"divergent extracted member: {target}")
                crc = 0
                with target.open("rb") as existing:
                    for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                if crc & 0xFFFFFFFF != member.CRC:
                    raise FileExistsError(f"divergent extracted member: {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify public J-HMDB Sentences Raw"
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    args = parser.parse_args()
    raw_root = args.raw_root.resolve()
    archives = raw_root / "archives"
    extracted = raw_root / "extracted"
    archives.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        destination = archives / source.name
        if not destination.exists():
            temporary = archives / f".{source.name}.download"
            if temporary.exists():
                raise FileExistsError(temporary)
            urllib.request.urlretrieve(source.url, temporary)
            verify(temporary, source)
            temporary.rename(destination)
        verify(destination, source)
    safe_extract(archives / "JHMDB_video.zip", extracted)
    safe_extract(archives / "puppet_mask.zip", extracted)
    annotation = extracted / "jhmdb_annotation.txt"
    if annotation.exists() and digest(annotation) != SOURCES[2].sha256:
        raise FileExistsError(f"refusing to overwrite divergent file: {annotation}")
    if not annotation.exists():
        shutil.copy2(archives / "jhmdb_annotation.txt", annotation)
    print(f"prepared verified Raw under {raw_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
