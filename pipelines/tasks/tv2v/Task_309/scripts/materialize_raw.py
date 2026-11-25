#!/usr/bin/env python3
"""Safely materialize one exact official VidOR ZIP archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import tempfile
import zlib
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def crc32_file(path: Path) -> int:
    value = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value = zlib.crc32(block, value)
    return value & 0xFFFFFFFF


def write_exact(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def safe_infos(archive: zipfile.ZipFile) -> tuple[zipfile.ZipInfo, ...]:
    infos: list[zipfile.ZipInfo] = []
    seen: set[str] = set()
    for info in archive.infolist():
        name = info.filename
        pure = PurePosixPath(name)
        mode = (info.external_attr >> 16) & 0xFFFF
        if (
            pure.is_absolute()
            or ".." in pure.parts
            or not pure.parts
            or name in seen
            or info.is_dir()
            or stat.S_ISLNK(mode)
            or stat.S_ISCHR(mode)
            or stat.S_ISBLK(mode)
            or stat.S_ISFIFO(mode)
            or stat.S_ISSOCK(mode)
        ):
            raise ValueError(f"Unsafe or unsupported ZIP member: {name}")
        if pure.parts[0] not in {"training", "validation", "video"}:
            raise ValueError(f"Unexpected VidOR ZIP root: {name}")
        if pure.suffix not in {".json", ".mp4"}:
            raise ValueError(f"Unexpected VidOR ZIP payload type: {name}")
        seen.add(name)
        infos.append(info)
    if not infos:
        raise ValueError("VidOR ZIP archive is empty")
    suffixes = {PurePosixPath(info.filename).suffix for info in infos}
    if len(suffixes) != 1:
        raise ValueError("VidOR archive mixes annotation and video members")
    suffix = next(iter(suffixes))
    roots = {PurePosixPath(info.filename).parts[0] for info in infos}
    if (suffix == ".mp4" and roots != {"video"}) or (
        suffix == ".json" and not roots <= {"training", "validation"}
    ):
        raise ValueError("VidOR ZIP member root differs from its payload type")
    return tuple(infos)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--members-file", type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    archive_path = args.archive.resolve()
    dataset_root = args.dataset_root.resolve()
    if not archive_path.is_file():
        raise ValueError(f"Archive is missing: {archive_path}")
    if archive_path.stat().st_size != args.expected_bytes:
        raise ValueError("Archive byte count differs from the immutable inventory")
    actual_sha = hash_file(archive_path)
    if actual_sha != args.expected_sha256:
        raise ValueError("Archive SHA-256 differs from the immutable inventory")
    requested: set[str] | None = None
    if args.members_file is not None:
        requested = {
            line.strip()
            for line in args.members_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if not requested:
            raise ValueError("members-file does not select any member")

    with zipfile.ZipFile(archive_path) as archive:
        infos = safe_infos(archive)
        by_name = {info.filename: info for info in infos}
        if requested is not None:
            missing = sorted(requested - set(by_name))
            if missing:
                raise ValueError(f"Requested members are absent: {missing[:8]}")
            selected = tuple(by_name[name] for name in sorted(requested))
        else:
            selected = tuple(sorted(infos, key=lambda info: info.filename))
        kind = "annotations" if PurePosixPath(infos[0].filename).suffix == ".json" else "videos"
        video_split: str | None = None
        if kind == "videos":
            if archive_path.name == "validation-video.zip":
                video_split = "validation"
            elif archive_path.name.startswith("training-video-part"):
                video_split = "training"
            else:
                raise ValueError("Video archive name cannot determine the official split")
        created = skipped = extracted_bytes = 0
        materialized: list[str] = []
        for info in selected:
            pure_member = PurePosixPath(info.filename)
            if kind == "videos":
                assert video_split is not None
                destination = (
                    dataset_root
                    / kind
                    / video_split
                    / PurePosixPath(*pure_member.parts[1:])
                )
            else:
                destination = dataset_root / kind / pure_member
            if destination.exists():
                if (
                    not destination.is_file()
                    or destination.stat().st_size != info.file_size
                    or crc32_file(destination) != info.CRC
                ):
                    raise FileExistsError(f"Existing materialized member differs: {destination}")
                skipped += 1
                materialized.append(info.filename)
                extracted_bytes += info.file_size
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                prefix=f".{destination.name}.",
                dir=destination.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                crc = 0
                written = 0
                try:
                    with archive.open(info) as source:
                        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                            temporary.write(block)
                            crc = zlib.crc32(block, crc)
                            written += len(block)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                except BaseException:
                    temporary_path.unlink(missing_ok=True)
                    raise
            if written != info.file_size or (crc & 0xFFFFFFFF) != info.CRC:
                temporary_path.unlink(missing_ok=True)
                raise ValueError(f"Extracted member failed size/CRC: {info.filename}")
            try:
                os.link(temporary_path, destination)
            except FileExistsError as error:
                raise FileExistsError(
                    f"Materialization create-once race: {destination}"
                ) from error
            finally:
                temporary_path.unlink(missing_ok=True)
            created += 1
            materialized.append(info.filename)
            extracted_bytes += written

        archive_manifest: dict[str, Any] = {
            "schema": "task309-vidor-archive-members/1",
            "archive_name": archive_path.name,
            "archive_bytes": archive_path.stat().st_size,
            "archive_sha256": actual_sha,
            "kind": kind,
            "member_count": len(infos),
            "members": {
                info.filename: {
                    "bytes": info.file_size,
                    "compressed_bytes": info.compress_size,
                    "crc32": f"{info.CRC:08x}",
                }
                for info in sorted(infos, key=lambda item: item.filename)
            },
        }
        archive_manifest["manifest_sha256"] = hashlib.sha256(
            json.dumps(
                archive_manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        write_exact(
            dataset_root / "manifests" / f"{archive_path.name}.json",
            json.dumps(archive_manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
            + b"\n",
        )
    report = {
        "schema": "task309-vidor-materialization/1",
        "archive_name": archive_path.name,
        "archive_sha256": actual_sha,
        "archive_member_count": len(infos),
        "selected_member_count": len(selected),
        "created_member_count": created,
        "skipped_exact_member_count": skipped,
        "materialized_bytes": extracted_bytes,
        "materialized_members": materialized,
        "status": "PASS",
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if args.report is not None:
        write_exact(args.report.resolve(), payload)
    print(json.dumps({
        key: value
        for key, value in report.items()
        if key != "materialized_members"
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}")
        raise SystemExit(2) from None
