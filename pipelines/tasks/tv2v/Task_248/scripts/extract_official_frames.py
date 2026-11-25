#!/usr/bin/env python3
"""Safely extract only TAO frames declared by the official v1.2 annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile, ZipInfo


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_TRAIN_IMAGES,
    EXPECTED_VALIDATION_IMAGES,
    TAO_HF_ARCHIVES,
    TAO_HF_REPOSITORY,
    TAO_HF_REVISION,
)
from src.pipeline.source import canonical_bytes  # noqa: E402


ANNOTATION_SPLITS = (
    ("train", "train", EXPECTED_TRAIN_IMAGES),
    ("validation", "val", EXPECTED_VALIDATION_IMAGES),
)
ALLOWED_ARCHIVE_SUFFIXES = {".jpg", ".zip"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    path.write_bytes(payload)


def validate_member(info: ZipInfo, archive_path: str) -> PurePosixPath:
    if "\\" in info.filename or "\x00" in info.filename:
        raise ValueError(f"Unsafe ZIP member name in {archive_path}: {info.filename!r}")
    path = PurePosixPath(info.filename)
    mode = (info.external_attr >> 16) & 0xFFFF
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or info.flag_bits & 0x1
        or stat.S_ISLNK(mode)
    ):
        raise ValueError(f"Unsafe ZIP member in {archive_path}: {info.filename!r}")
    if not info.is_dir() and path.suffix.lower() not in ALLOWED_ARCHIVE_SUFFIXES:
        raise ValueError(
            f"Unexpected file type in frozen archive {archive_path}: {info.filename!r}"
        )
    return path


def declared_frames(raw_root: Path) -> tuple[
    dict[str, tuple[str, ...]], dict[str, str]
]:
    by_archive: dict[str, list[str]] = defaultdict(list)
    annotation_digests: dict[str, str] = {}
    expected_archive_paths = set(TAO_HF_ARCHIVES)
    for annotation_split, path_split, expected_count in ANNOTATION_SPLITS:
        annotation_path = (
            raw_root / "annotations" / f"{annotation_split}_with_freeform.json"
        )
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        images = annotation.get("images")
        if not isinstance(images, list) or len(images) != expected_count:
            raise ValueError(
                f"TAO {annotation_split} official image count is not frozen v1.2"
            )
        annotation_digests[annotation_path.name] = sha256_file(annotation_path)
        for image in images:
            file_name = image.get("file_name")
            file_path = PurePosixPath(file_name) if isinstance(file_name, str) else None
            if (
                file_path is None
                or file_path.is_absolute()
                or ".." in file_path.parts
                or len(file_path.parts) < 4
                or file_path.parts[0] != path_split
                or file_path.suffix.lower() != ".jpg"
            ):
                raise ValueError(
                    "Malformed TAO "
                    f"{annotation_split} official frame path: {file_name!r}"
                )
            dataset = file_path.parts[1]
            archive_path = f"frames/{path_split}/{dataset}.zip"
            if archive_path not in expected_archive_paths:
                raise ValueError(f"Official frame maps to unknown archive: {file_name}")
            by_archive[archive_path].append("/".join(file_path.parts[2:]))
    frozen: dict[str, tuple[str, ...]] = {}
    for archive_path in sorted(TAO_HF_ARCHIVES):
        names = tuple(sorted(by_archive.get(archive_path, ())))
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate official frame path for {archive_path}")
        frozen[archive_path] = names
    if sum(len(names) for names in frozen.values()) != (
        EXPECTED_TRAIN_IMAGES + EXPECTED_VALIDATION_IMAGES
    ):
        raise ValueError("Official frame whitelist count is not frozen TAO v1.2")
    return frozen, annotation_digests


def materialize(destination: Path, payload: bytes) -> str:
    if destination.exists():
        if not destination.is_file() or destination.read_bytes() != payload:
            raise FileExistsError(
                f"Refusing to overwrite different extracted frame: {destination}"
            )
        return "verified-existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=destination.parent, prefix=f".{destination.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return "extracted"


def upstream_manifest_digest(raw_root: Path) -> str:
    path = raw_root / "provenance" / "huggingface_files.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    digest = manifest.get("manifest_digest_sha256")
    if (
        manifest.get("repository") != TAO_HF_REPOSITORY
        or manifest.get("revision") != TAO_HF_REVISION
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        raise ValueError("Upstream archive manifest is not frozen Task 248")
    payload = dict(manifest)
    payload.pop("manifest_digest_sha256", None)
    if hashlib.sha256(canonical_bytes(payload)).hexdigest() != digest:
        raise ValueError("Upstream archive manifest digest does not match")
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    archives_root = args.archives_root.resolve()
    raw_root = args.raw_root.resolve()
    if not archives_root.is_dir():
        parser.error("--archives-root must be an existing directory")
    if not (raw_root / "annotations").is_dir():
        parser.error("--raw-root must contain the official annotations directory")

    whitelist, annotation_digests = declared_frames(raw_root)
    records: list[dict[str, Any]] = []
    extracted_count = verified_count = 0
    for archive_path, expected_archive_size in sorted(TAO_HF_ARCHIVES.items()):
        archive = archives_root / archive_path
        if not archive.is_file() or archive.stat().st_size != expected_archive_size:
            raise ValueError(f"Frozen archive path/size mismatch: {archive_path}")
        with ZipFile(archive) as handle:
            infos = handle.infolist()
            for info in infos:
                validate_member(info, archive_path)
            file_infos = [info for info in infos if not info.is_dir()]
            if len(file_infos) != len({info.filename for info in file_infos}):
                raise ValueError(f"Duplicate ZIP member in {archive_path}")
            by_name = {info.filename: info for info in file_infos}
            wanted = whitelist[archive_path]
            missing = [name for name in wanted if name not in by_name]
            if missing:
                raise ValueError(
                    f"Official frames missing from {archive_path}: {missing[:5]}"
                )
            frame_bytes = 0
            for name in wanted:
                info = by_name[name]
                if PurePosixPath(info.filename).suffix.lower() != ".jpg":
                    raise ValueError(
                        f"Official frame is not a JPEG member: {archive_path}:{name}"
                    )
                payload = handle.read(info)
                frame_bytes += len(payload)
                relative_archive = PurePosixPath(archive_path)
                destination = (
                    raw_root
                    / "frames"
                    / relative_archive.parts[1]
                    / relative_archive.stem
                    / Path(*PurePosixPath(name).parts)
                )
                status = materialize(destination, payload)
                if status == "extracted":
                    extracted_count += 1
                else:
                    verified_count += 1
            records.append(
                {
                    "archive_path": archive_path,
                    "archive_size_bytes": expected_archive_size,
                    "archive_member_file_count": len(file_infos),
                    "declared_frame_count": len(wanted),
                    "declared_frame_bytes": frame_bytes,
                    "ignored_non_gt_member_count": len(file_infos) - len(wanted),
                    "ignored_nested_zip_count": sum(
                        PurePosixPath(info.filename).suffix.lower() == ".zip"
                        for info in file_infos
                    ),
                }
            )

    report: dict[str, Any] = {
        "schema_version": "task-248-official-frame-extraction/1",
        "repository": TAO_HF_REPOSITORY,
        "revision": TAO_HF_REVISION,
        "selection": "annotation-declared-jpeg-members-only",
        "upstream_archive_manifest_digest_sha256": upstream_manifest_digest(raw_root),
        "annotation_sha256": annotation_digests,
        "archives": records,
        "archive_count": len(records),
        "official_frame_count": sum(
            record["declared_frame_count"] for record in records
        ),
        "official_frame_bytes": sum(
            record["declared_frame_bytes"] for record in records
        ),
    }
    report["report_digest_sha256"] = hashlib.sha256(canonical_bytes(report)).hexdigest()
    write_same_or_fail(
        args.report.resolve(),
        json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n",
    )
    print(
        json.dumps(
            {
                "archive_count": report["archive_count"],
                "official_frame_count": report["official_frame_count"],
                "official_frame_bytes": report["official_frame_bytes"],
                "extracted_count": extracted_count,
                "verified_existing_count": verified_count,
                "report_digest_sha256": report["report_digest_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
