from __future__ import annotations

import hashlib
import io
import json
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np

from .config import (
    ALLOWED_BETAS,
    ALLOWED_SOURCES,
    ALLOWED_SPLITS,
    EXPECTED_CANDIDATES,
    EXPECTED_FRAME_PAIRS,
    EXPECTED_LINEAGES,
    RAW_PREFIX,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_ETAG,
    SOURCE_ARCHIVE_LAST_MODIFIED,
    SOURCE_ARCHIVE_NAME,
    SOURCE_ARCHIVE_URL,
    SOURCE_INVENTORY_URI,
    SOURCE_PACKAGE_PREFIX,
    TASK_ID,
    TASK_NAME,
)
from .s3_store import S3Store, file_sha256
from .source import sequence_digest


@dataclass(frozen=True)
class LineageDescriptor:
    index: int
    source: str
    split: str
    source_split: str
    lineage_id: str
    gt_members: tuple[zipfile.ZipInfo, ...]
    variants: tuple[tuple[str, str, tuple[zipfile.ZipInfo, ...]], ...]


def _canonical_json(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_bytes(
        json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    )
    temporary.replace(path)


def _tar_add_bytes(archive: tarfile.TarFile, name: str, value: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(value)
    info.mtime = 0
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    archive.addfile(info, io.BytesIO(value))


def _safe_zip_name(name: str) -> PurePosixPath:
    if "\\" in name or "\x00" in name:
        raise ValueError(f"unsafe ZIP member name: {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member name: {name!r}")
    return path


def _read_text_member(archive: zipfile.ZipFile, name: str) -> str:
    value = archive.read(name)
    return value.decode("utf-8")


def _mapping_records(
    archive: zipfile.ZipFile,
    source: str,
    split: str,
) -> list[tuple[str, str, str, int]]:
    name = f"HazeWorld/gt/{source}/mapping_info_GT_{split}.txt"
    records: list[tuple[str, str, str, int]] = []
    for line_number, raw_line in enumerate(
        _read_text_member(archive, name).splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"{name}:{line_number} must have four fields")
        source_split, destination_split, lineage_id, raw_count = fields
        if destination_split != split:
            raise ValueError(f"{name}:{line_number} destination split mismatch")
        try:
            count = int(raw_count)
        except ValueError as error:
            raise ValueError(f"{name}:{line_number} invalid frame count") from error
        if count <= 0:
            raise ValueError(f"{name}:{line_number} frame count must be positive")
        records.append((source_split, destination_split, lineage_id, count))
    return records


def discover_lineages(archive: zipfile.ZipFile) -> tuple[LineageDescriptor, ...]:
    folder_members: dict[
        tuple[str, str, str, str], list[zipfile.ZipInfo]
    ] = {}
    for info in archive.infolist():
        path = _safe_zip_name(info.filename)
        if info.is_dir() or len(path.parts) != 6:
            continue
        root, kind, source, source_split, folder, frame_name = path.parts
        if root != "HazeWorld" or kind not in {"gt", "hazy"}:
            continue
        if source not in ALLOWED_SOURCES:
            continue
        if "cityscapes" in info.filename.lower():
            raise ValueError("Cityscapes member entered the five-source allowlist")
        if PurePosixPath(frame_name).suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        folder_members.setdefault(
            (kind, source, source_split, folder), []
        ).append(info)
    for members in folder_members.values():
        members.sort(
            key=lambda item: PurePosixPath(item.filename).name.encode("utf-8")
        )

    descriptors: list[LineageDescriptor] = []
    seen_lineages: set[tuple[str, str, str]] = set()
    for source in ALLOWED_SOURCES:
        for split in ALLOWED_SPLITS:
            records = _mapping_records(archive, source, split)
            records.sort(key=lambda item: item[2].encode("utf-8"))
            for source_split, _, lineage_id, expected_count in records:
                identity = (source, source_split, lineage_id)
                if identity in seen_lineages:
                    raise ValueError(f"lineage crosses official splits: {identity}")
                seen_lineages.add(identity)
                gt_key = ("gt", source, source_split, lineage_id)
                gt_members = tuple(folder_members.get(gt_key, ()))
                if len(gt_members) != expected_count:
                    raise ValueError(
                        f"{identity} GT count {len(gt_members)} != {expected_count}"
                    )
                frame_names = tuple(
                    PurePosixPath(info.filename).name for info in gt_members
                )
                variants_by_beta: dict[
                    str, tuple[str, tuple[zipfile.ZipInfo, ...]]
                ] = {}
                for (kind, item_source, item_split, folder), members in folder_members.items():
                    if (
                        kind != "hazy"
                        or item_source != source
                        or item_split != source_split
                    ):
                        continue
                    pieces = folder.rsplit("_", 2)
                    if len(pieces) != 3 or pieces[0] != lineage_id:
                        continue
                    beta = pieces[-1]
                    if beta not in ALLOWED_BETAS:
                        continue
                    if beta in variants_by_beta:
                        raise ValueError(f"{identity} has duplicate beta {beta}")
                    variant_members = tuple(members)
                    if (
                        tuple(
                            PurePosixPath(info.filename).name
                            for info in variant_members
                        )
                        != frame_names
                    ):
                        raise ValueError(f"{identity} beta {beta} frame-name mismatch")
                    variants_by_beta[beta] = (folder, variant_members)
                if set(variants_by_beta) != set(ALLOWED_BETAS):
                    raise ValueError(f"{identity} beta family is incomplete")
                descriptors.append(
                    LineageDescriptor(
                        index=len(descriptors),
                        source=source,
                        split=split,
                        source_split=source_split,
                        lineage_id=lineage_id,
                        gt_members=gt_members,
                        variants=tuple(
                            (
                                beta,
                                variants_by_beta[beta][0],
                                variants_by_beta[beta][1],
                            )
                            for beta in ALLOWED_BETAS
                        ),
                    )
                )
    if len(descriptors) != EXPECTED_LINEAGES:
        raise ValueError(
            f"discovered {len(descriptors)} lineages, expected {EXPECTED_LINEAGES}"
        )
    return tuple(descriptors)


def _decode_jpeg(value: bytes, field: str) -> tuple[int, int]:
    frame = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"JPEG decode failed: {field}")
    height, width = frame.shape[:2]
    if min(width, height) <= 0:
        raise ValueError(f"invalid JPEG geometry: {field}")
    return width, height


def build_lineage_package(
    archive: zipfile.ZipFile,
    descriptor: LineageDescriptor,
    destination: Path,
) -> dict[str, Any]:
    frame_names = tuple(
        PurePosixPath(info.filename).name for info in descriptor.gt_members
    )
    lineage_record = {
        "schema_version": "task132-lineage-package/1",
        "source": descriptor.source,
        "split": descriptor.split,
        "source_split": descriptor.source_split,
        "lineage_id": descriptor.lineage_id,
        "frame_names": list(frame_names),
        "betas": list(ALLOWED_BETAS),
    }
    member_manifest: list[dict[str, Any]] = []
    gt_digests: list[str] = []
    variant_records: list[dict[str, Any]] = []
    geometry: tuple[int, int] | None = None
    with tarfile.open(destination, mode="w", format=tarfile.PAX_FORMAT) as output:
        identity_bytes = _canonical_json(lineage_record)
        _tar_add_bytes(output, "lineage.json", identity_bytes)
        member_manifest.append(
            {
                "name": "lineage.json",
                "bytes": len(identity_bytes),
                "sha256": hashlib.sha256(identity_bytes).hexdigest(),
            }
        )
        for info, frame_name in zip(descriptor.gt_members, frame_names):
            value = archive.read(info)
            observed_geometry = _decode_jpeg(value, info.filename)
            if geometry is None:
                geometry = observed_geometry
            elif observed_geometry != geometry:
                raise ValueError(
                    f"{descriptor.lineage_id} contains mixed GT geometry"
                )
            digest = hashlib.sha256(value).hexdigest()
            gt_digests.append(digest)
            tar_name = f"gt/{frame_name}"
            _tar_add_bytes(output, tar_name, value)
            member_manifest.append(
                {
                    "name": tar_name,
                    "bytes": len(value),
                    "sha256": digest,
                    "zip_crc32": f"{info.CRC:08x}",
                }
            )
        assert geometry is not None
        for beta, hazy_folder, members in descriptor.variants:
            digests: list[str] = []
            for info, frame_name in zip(members, frame_names):
                value = archive.read(info)
                if _decode_jpeg(value, info.filename) != geometry:
                    raise ValueError(
                        f"{descriptor.lineage_id} beta {beta} geometry mismatch"
                    )
                digest = hashlib.sha256(value).hexdigest()
                digests.append(digest)
                tar_name = f"hazy/{beta}/{frame_name}"
                _tar_add_bytes(output, tar_name, value)
                member_manifest.append(
                    {
                        "name": tar_name,
                        "bytes": len(value),
                        "sha256": digest,
                        "zip_crc32": f"{info.CRC:08x}",
                    }
                )
            variant_records.append(
                {
                    "beta": beta,
                    "hazy_folder": hazy_folder,
                    "frame_sha256": digests,
                    "sequence_sha256": sequence_digest(tuple(digests)),
                }
            )
    width, height = geometry
    manifest_digest = hashlib.sha256(_canonical_json(member_manifest)).hexdigest()
    return {
        "index": descriptor.index,
        "source": descriptor.source,
        "split": descriptor.split,
        "source_split": descriptor.source_split,
        "lineage_id": descriptor.lineage_id,
        "frame_names": list(frame_names),
        "gt_frame_sha256": gt_digests,
        "gt_sequence_sha256": sequence_digest(tuple(gt_digests)),
        "width": width,
        "height": height,
        "object": {
            "uri": "",
            "bytes": destination.stat().st_size,
            "sha256": file_sha256(destination),
            "version_id": "",
        },
        "member_manifest_sha256": manifest_digest,
        "variants": variant_records,
    }


def _lineage_object_uri(descriptor: LineageDescriptor) -> str:
    return (
        f"{SOURCE_PACKAGE_PREFIX}lineages/{descriptor.source}/"
        f"{descriptor.split}/{descriptor.index:06d}-{descriptor.lineage_id}.tar"
    )


def _load_resume_record(path: Path, descriptor: LineageDescriptor) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record.get("index") != descriptor.index
        or record.get("source") != descriptor.source
        or record.get("split") != descriptor.split
        or record.get("source_split") != descriptor.source_split
        or record.get("lineage_id") != descriptor.lineage_id
    ):
        raise ValueError(f"resume record identity mismatch: {path}")
    return record


class RawStager:
    def __init__(
        self,
        *,
        archive_path: Path,
        work_root: Path,
        profile: str | None,
        region: str,
    ) -> None:
        self.archive_path = Path(archive_path)
        self.work_root = Path(work_root)
        self.store = S3Store(profile=profile, region=region)

    def _archive_identity(self) -> str:
        if (
            not self.archive_path.is_file()
            or self.archive_path.stat().st_size != SOURCE_ARCHIVE_BYTES
        ):
            raise ValueError(
                f"{SOURCE_ARCHIVE_NAME} must be exactly {SOURCE_ARCHIVE_BYTES} bytes"
            )
        return file_sha256(self.archive_path)

    def run(self) -> dict[str, Any]:
        archive_sha256 = self._archive_identity()
        records_root = self.work_root / "records"
        package_root = self.work_root / "packages"
        records_root.mkdir(parents=True, exist_ok=True)
        package_root.mkdir(parents=True, exist_ok=True)
        lineages: list[dict[str, Any]] = []
        with zipfile.ZipFile(self.archive_path) as archive:
            descriptors = discover_lineages(archive)
            for descriptor in descriptors:
                record_path = records_root / f"{descriptor.index:06d}.json"
                object_uri = _lineage_object_uri(descriptor)
                if record_path.exists():
                    record = _load_resume_record(record_path, descriptor)
                    obj = record["object"]
                    verified = self.store.verify(
                        object_uri,
                        expected_bytes=obj["bytes"],
                        expected_sha256=obj["sha256"],
                    )
                    if obj["version_id"] and verified.version_id != obj["version_id"]:
                        raise ValueError(
                            f"Raw VersionId drift for lineage {descriptor.index}"
                        )
                    lineages.append(record)
                    print(
                        f"verified-existing lineage {descriptor.index + 1}/"
                        f"{EXPECTED_LINEAGES}",
                        flush=True,
                    )
                    continue
                with tempfile.NamedTemporaryFile(
                    prefix=f"task132-{descriptor.index:06d}-",
                    suffix=".tar",
                    dir=package_root,
                    delete=False,
                ) as temporary:
                    package_path = Path(temporary.name)
                try:
                    record = build_lineage_package(
                        archive,
                        descriptor,
                        package_path,
                    )
                    record["object"]["uri"] = object_uri
                    uploaded = self.store.put_file_no_overwrite(
                        package_path,
                        object_uri,
                    )
                    record["object"]["version_id"] = uploaded.version_id
                    if (
                        uploaded.bytes != record["object"]["bytes"]
                        or uploaded.sha256 != record["object"]["sha256"]
                    ):
                        raise ValueError(
                            f"uploaded lineage identity mismatch: {descriptor.index}"
                        )
                    _write_json_atomic(record_path, record)
                    lineages.append(record)
                    print(
                        f"{uploaded.action} lineage {descriptor.index + 1}/"
                        f"{EXPECTED_LINEAGES}",
                        flush=True,
                    )
                finally:
                    package_path.unlink(missing_ok=True)

        candidate_projection: list[dict[str, Any]] = []
        total_frame_pairs = 0
        for lineage in lineages:
            frame_count = len(lineage["frame_names"])
            for beta in ALLOWED_BETAS:
                candidate_projection.append(
                    {
                        "index": len(candidate_projection),
                        "lineage_index": lineage["index"],
                        "beta": beta,
                    }
                )
                total_frame_pairs += frame_count
        if (
            len(lineages) != EXPECTED_LINEAGES
            or len(candidate_projection) != EXPECTED_CANDIDATES
            or total_frame_pairs != EXPECTED_FRAME_PAIRS
        ):
            raise ValueError("staged Task 132 counts differ from the frozen contract")
        inventory = {
            "schema_version": "task132-source-inventory/1",
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "source_release": {
                "name": SOURCE_ARCHIVE_NAME,
                "url": SOURCE_ARCHIVE_URL,
                "bytes": SOURCE_ARCHIVE_BYTES,
                "sha256": archive_sha256,
                "last_modified": SOURCE_ARCHIVE_LAST_MODIFIED,
                "etag": SOURCE_ARCHIVE_ETAG,
                "included_sources": list(ALLOWED_SOURCES),
                "cityscapes_included": False,
                "transmission_maps_included": False,
            },
            "candidate_order": (
                "source-order, split train/test, lineage UTF-8 byte order, "
                "beta numeric order"
            ),
            "lineage_count": len(lineages),
            "candidate_count": len(candidate_projection),
            "total_source_bytes": sum(item["object"]["bytes"] for item in lineages),
            "lineages": lineages,
            "candidates": candidate_projection,
        }
        inventory_path = self.work_root / "source-inventory.json"
        _write_json_atomic(inventory_path, inventory)
        inventory_object = self.store.put_file_no_overwrite(
            inventory_path,
            SOURCE_INVENTORY_URI,
        )
        audit = {
            "schema_version": "task132-raw-staging-audit/1",
            "raw_prefix": RAW_PREFIX,
            "source_archive": {
                "bytes": SOURCE_ARCHIVE_BYTES,
                "sha256": archive_sha256,
            },
            "lineage_objects": len(lineages),
            "candidate_count": len(candidate_projection),
            "frame_pair_count": total_frame_pairs,
            "source_package_bytes": inventory["total_source_bytes"],
            "source_inventory": {
                "uri": SOURCE_INVENTORY_URI,
                "bytes": inventory_object.bytes,
                "sha256": inventory_object.sha256,
                "version_id": inventory_object.version_id,
            },
            "included_sources": list(ALLOWED_SOURCES),
            "cityscapes_included": False,
            "transmission_maps_included": False,
            "privacy_disposition": (
                "owner-directed retain; restrict Raw-derived review media as needed"
            ),
            "license_status": "not evaluated; no rights claim",
            "complete": True,
        }
        audit_path = self.work_root / "2026-07-31_raw-staging-audit.json"
        _write_json_atomic(audit_path, audit)
        audit_uri = f"{RAW_PREFIX}audit/2026-07-31_raw-staging-audit.json"
        audit_object = self.store.put_file_no_overwrite(audit_path, audit_uri)
        audit["audit_object"] = {
            "uri": audit_uri,
            "bytes": audit_object.bytes,
            "sha256": audit_object.sha256,
            "version_id": audit_object.version_id,
        }
        return audit
